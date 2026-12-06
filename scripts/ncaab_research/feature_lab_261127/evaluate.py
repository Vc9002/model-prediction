"""NCAAB feature lab, Task 2: guarded evaluation under the pinned rule (quick 261127-2zu, research only).

The target-game outcome join happens only here, after the pinned rule commit. Stages, in this order:

    plumbing  shuffled-residual plumbing check (5 seeds); stops with LEAK_SUSPECT on a leak
    screen    train-only fits, grid / alpha / threshold chosen on validation, validation screen + shortlist
    holdout   ONE logged read of the locked holdout for the shortlist (read_log line written first)
    card      renders feature_lab_card.md from the result JSONs only (no outcome is read)

``plumbing`` and ``screen`` drop every row on or after the holdout start before the outcome join, and the
score loader is capped at that date, so no holdout score is in memory before the read-log line exists.

Operator rule (2026-11-27): no testing on settled 2026-27 games. A library row of season >= 2027 or Eastern
day >= 2026-07-01 makes the script exit 2 before any score is read, and the score loader drops locked records
on their date / season fields before a score field is touched.

Research only: reads the gitignored library and the scoreboard archives; writes only
outputs/ncaab/feature_lab_261127/. No runtime-root, ledger, config or served-code access. Prices are cents or
percent only. Use (repo root): ``OPENBLAS_NUM_THREADS=1 .venv/Scripts/python <this file> <stage>``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "src", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import lab_common as lc

from model_prediction.portfolio.auto_buyer_ledger import taker_fee_per_share

RULE_PATH = HERE / "rule_feature_lab_261127.json"
STAMP_PATH = HERE / "rule_feature_lab_261127.sha256"
RULE_REL = "scripts/ncaab_research/feature_lab_261127/rule_feature_lab_261127.json"
STAMP_REL = "scripts/ncaab_research/feature_lab_261127/rule_feature_lab_261127.sha256"
RULE_COMMIT = "83ae2e69"  # amendment A1 (target (a) baseline intercept); supersedes a1be8c98 (rule f03973e4)
OUT = REPO / "outputs" / "ncaab" / "feature_lab_261127"
MANIFEST_PATH = OUT / "library_manifest.json"
READ_LOG = OUT / "read_log.jsonl"
DATA_MKT = REPO / "data" / "research" / "ncaab_market"
SCOREBOARDS = (DATA_MKT / "scoreboard.jsonl", DATA_MKT / "backfill_261120" / "scoreboard.jsonl")

DF_T = 8.0  # served v7 margin distribution 't8' (grader.DF_T)
PLUMBING_SEEDS = (1, 2, 3, 4, 5)
LEAK_SHARE = 0.10
Y_COLS = ("y_a_spread", "y_a_total", "y_b_spread", "y_b_total")
EPS = 1e-6


def refuse(msg: str) -> None:
    print(f"REFUSED: {msg}", file=sys.stderr)
    raise SystemExit(2)


# ============================================================================================ guard
def git_check(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard(
    rule_path: Path = RULE_PATH,
    stamp_path: Path = STAMP_PATH,
    manifest_path: Path = MANIFEST_PATH,
    library_path: Path | None = None,
    git: Callable[[list[str]], bool] | None = git_check,
) -> tuple[dict[str, Any], str]:
    """Rule sha vs stamp and manifest, rule commit ancestry, clean committed copies, library sha. Else exit 2."""
    rule = json.loads(Path(rule_path).read_text(encoding="utf-8"))
    sha = lc.canonical_sha256(rule)
    stamp = Path(stamp_path).read_text(encoding="utf-8").split()[0]
    if sha != stamp:
        refuse(f"rule sha {sha[:12]} != stamp {stamp[:12]}")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("rule_sha256") != sha:
        refuse("manifest rule_sha256 differs from the rule")
    if git is not None:
        if not git(["merge-base", "--is-ancestor", RULE_COMMIT, "HEAD"]):
            refuse(f"rule commit {RULE_COMMIT} is not an ancestor of HEAD")
        for rel in (RULE_REL, STAMP_REL):
            if not git(["diff", "--quiet", "HEAD", "--", rel]):
                refuse(f"working copy of {rel} differs from the committed copy")
    lib = Path(library_path) if library_path is not None else REPO / rule["library"]["path"]
    lib_sha = lc.sha256_file(lib)
    if lib_sha != manifest.get("library_sha256") or lib_sha != rule["library"]["sha256"]:
        refuse(f"library sha {lib_sha[:12]} differs from the manifest / rule")
    return rule, sha


def load_library(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    lc.assert_outcome_free(df.columns)
    locked = [lc.is_locked(int(s), str(d)) for s, d in zip(df["season"], df["game_date"], strict=True)]
    if any(locked):
        refuse(f"{sum(locked)} library rows are in the sealed 2026-27 window (operator rule)")
    df["event_id"] = df["event_id"].astype(str)
    df["home_team_id"] = df["home_team_id"].astype(str)
    return df.reset_index(drop=True)


# ============================================================================================ outcomes
def _iso(d: str) -> str:
    d = str(d)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 and d.isdigit() else d[:10]


def load_outcomes(
    wanted: dict[str, str], paths: Iterable[Path] = SCOREBOARDS, date_cap: str | None = None
) -> tuple[dict[str, tuple[float, float]], dict[str, int]]:
    """Final scores by event id. Locked records (and, with ``date_cap``, days >= cap) are dropped on their
    date / season fields before any score field is read. Main archive first, first seen wins."""
    out: dict[str, tuple[float, float]] = {}
    stats: Counter[str] = Counter()
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                day = rec.get("date")
                if day is None or rec.get("http_status") != 200:
                    continue
                if lc.is_locked(None, _iso(day)):
                    stats["locked_records_skipped"] += 1
                    continue
                for e in rec.get("events") or []:
                    sy, start = e.get("season_year"), e.get("start_utc")
                    if sy is None or not start:
                        continue
                    gd = lc.et_day(start)
                    if lc.is_locked(int(sy), gd):
                        stats["locked_events_skipped"] += 1
                        continue
                    if date_cap is not None and gd >= date_cap:
                        continue
                    eid = str(e.get("event_id"))
                    if eid not in wanted or eid in out or not e.get("completed"):
                        continue
                    hs, aw = e.get("home_score"), e.get("away_score")
                    if hs is None or aw is None:
                        continue
                    if str(e.get("home_team_id")) != wanted[eid]:
                        stats["home_team_mismatch"] += 1
                        continue
                    out[eid] = (float(hs), float(aw))
    stats["joined"] = len(out)
    return out, dict(stats)


def attach_outcomes(df: pd.DataFrame, scores: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Residual targets only; labels are always derived as baseline + residual."""
    keep = df["event_id"].isin(scores.keys())
    d = df.loc[keep].copy().reset_index(drop=True)
    if (d["season"] >= lc.LOCK_SEASON_MIN).any():
        raise AssertionError("a 2027-season game reached the outcome join")
    hs = d["event_id"].map(lambda e: scores[e][0]).astype(float)
    aw = d["event_id"].map(lambda e: scores[e][1]).astype(float)
    d["y_a_spread"] = (hs - aw) - d["served_mu_margin"]
    d["y_a_total"] = (hs + aw) - d["served_mu_total"]
    d["y_b_spread"] = (hs - aw) - d["line_spread_home"]
    d["y_b_total"] = (hs + aw) - d["line_total"]
    return d


def shuffle_residuals(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Permute each residual target within game date (among rows where it exists)."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    dates = d["game_date"].to_numpy()
    for col in Y_COLS:
        vals = d[col].to_numpy(float).copy()
        ok = np.flatnonzero(~np.isnan(vals))
        order = ok[np.argsort(dates[ok], kind="stable")]
        sd = dates[order]
        starts = np.flatnonzero(np.r_[True, sd[1:] != sd[:-1]])
        ends = np.r_[starts[1:], len(order)]
        newv = vals.copy()
        for s, e in zip(starts, ends, strict=True):
            idx = order[s:e]
            newv[idx] = vals[rng.permutation(idx)]
        d[col] = newv
    return d


# ============================================================================================ distributions
def dist_cdf(z: np.ndarray, dist: np.ndarray) -> np.ndarray:
    from scipy import stats

    z = np.asarray(z, dtype=float)
    is_t = np.asarray(dist) == "t8"
    return np.where(is_t, stats.t.cdf(z, df=DF_T), stats.norm.cdf(z))


def p_home_from_margin(mu: np.ndarray, scale: np.ndarray, dist: np.ndarray) -> np.ndarray:
    return 1.0 - dist_cdf((0.5 - np.asarray(mu, float)) / np.asarray(scale, float), dist)


def p_above_line(mu: np.ndarray, scale: np.ndarray, line: np.ndarray, dist: np.ndarray) -> np.ndarray:
    mu, scale, line = (np.asarray(a, float) for a in (mu, scale, line))
    integer = np.mod(line, 1.0) == 0
    above_int = 1.0 - dist_cdf((line + 0.5 - mu) / scale, dist)
    below_int = dist_cdf((line - 0.5 - mu) / scale, dist)
    above_half = 1.0 - dist_cdf((line - mu) / scale, dist)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(integer, above_int / np.maximum(above_int + below_int, 1e-12), above_half)


def brier_diff(p_base: np.ndarray, p_cand: np.ndarray, o: np.ndarray) -> np.ndarray:
    return (p_base - o) ** 2 - (p_cand - o) ** 2


def logloss_diff(p_base: np.ndarray, p_cand: np.ndarray, o: np.ndarray) -> np.ndarray:
    pb, pc = np.clip(p_base, EPS, 1 - EPS), np.clip(p_cand, EPS, 1 - EPS)
    return -(o * np.log(pb) + (1 - o) * np.log(1 - pb)) + (o * np.log(pc) + (1 - o) * np.log(1 - pc))


# ============================================================================================ bootstrap
class Boot:
    """Day-clustered bootstrap over one window: one seed-17 count matrix shared by every candidate."""

    def __init__(self, dates: Iterable[str], resamples: int, seed: int) -> None:
        self.days = np.array(sorted(set(dates)))
        d = len(self.days)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, d, size=(resamples, d))
        self.cnt = np.stack([np.bincount(r, minlength=d) for r in draws]).astype(float)
        self.resamples = resamples

    def inv(self, dates: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.days, np.asarray(dates))

    def per_day(self, inv: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=w, minlength=len(self.days))

    def ratio(self, inv: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.cnt @ self.per_day(inv, num)) / (self.cnt @ self.per_day(inv, den))


def q_low(samples: np.ndarray, q: float) -> float:
    s = samples[~np.isnan(samples)]
    return float(np.quantile(s, q, method="lower")) if len(s) else float("nan")


def q_high(samples: np.ndarray, q: float) -> float:
    s = samples[~np.isnan(samples)]
    return float(np.quantile(s, 1 - q, method="higher")) if len(s) else float("nan")


def summarize(
    point: float, boot: np.ndarray, n: int, alphas: dict[str, float] | None = None
) -> dict[str, Any]:
    b = boot[~np.isnan(boot)]
    out: dict[str, Any] = {
        "n": int(n),
        "point": float(point),
        "ci95": [q_low(boot, 0.025), q_high(boot, 0.025)],
        "se": float(b.std(ddof=1)) if len(b) > 1 else float("nan"),
        "p_one_sided": float((1 + (b <= 0).sum()) / (1 + len(b))) if len(b) else 1.0,
    }
    for name, a in (alphas or {}).items():
        out[f"lb_{name}"] = q_low(boot, a)
    return out


def mean_stat(bt: Boot, dates: np.ndarray, diff: np.ndarray, alphas: dict[str, float] | None = None) -> dict:
    if len(diff) == 0:
        return {
            "n": 0,
            "point": float("nan"),
            "ci95": [float("nan")] * 2,
            "se": float("nan"),
            "p_one_sided": 1.0,
        }
    inv = bt.inv(dates)
    boot = bt.ratio(inv, diff, np.ones_like(diff))
    return summarize(float(diff.mean()), boot, len(diff), alphas)


def rmse_stat(bt: Boot, dates: np.ndarray, e_base: np.ndarray, e_cand: np.ndarray) -> dict[str, Any]:
    inv = bt.inv(dates)
    n_d = bt.cnt @ bt.per_day(inv, np.ones_like(e_base))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = np.sqrt((bt.cnt @ bt.per_day(inv, e_base**2)) / n_d) - np.sqrt(
            (bt.cnt @ bt.per_day(inv, e_cand**2)) / n_d
        )
    point = math.sqrt(float((e_base**2).mean())) - math.sqrt(float((e_cand**2).mean()))
    out = summarize(point, boot, len(e_base))
    out["rmse_base"] = math.sqrt(float((e_base**2).mean()))
    out["rmse_cand"] = math.sqrt(float((e_cand**2).mean()))
    return out


def slope_stat(bt: Boot, dates: np.ndarray, pred: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    inv = bt.inv(dates)
    n, sx, sy, sxx, sxy = (
        bt.cnt @ bt.per_day(inv, w) for w in (np.ones_like(y), pred, y, pred * pred, pred * y)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        slopes = (sxy - sx * sy / n) / (sxx - sx * sx / n)
    pm, ym = pred.mean(), y.mean()
    spp = float(((pred - pm) ** 2).sum())
    pt = float(((pred - pm) * (y - ym)).sum() / spp) if spp > 0 else float("nan")
    return {"point": pt, "ci95": [q_low(slopes, 0.025), q_high(slopes, 0.025)]}


# ============================================================================================ betting
def win_profit(price: float) -> float:
    """Per unit staked at an all-in price (cents / 100): a win returns 1/price - 1, a loss -1."""
    return 1.0 / price - 1.0


def taker_all_in(ask: float) -> float:
    return ask + taker_fee_per_share(ask)


def side_bets(pred: np.ndarray, y: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, int]:
    """(take mask, win mask, pushes) for |adjusted - line| >= threshold, side = sign; pushes excluded."""
    reach = np.abs(pred) >= threshold
    take = reach & (y != 0)
    win = take & (np.sign(pred) == np.sign(y))
    return take, win, int((reach & (y == 0)).sum())


def side_record(
    bt: Boot,
    dates: np.ndarray,
    pred: np.ndarray,
    y: np.ndarray,
    threshold: float,
    prices: dict[str, float],
    alphas: dict[str, float] | None = None,
) -> dict[str, Any]:
    take, win, pushes = side_bets(pred, y, threshold)
    bets, wins = int(take.sum()), int(win.sum())
    out: dict[str, Any] = {
        "threshold": threshold,
        "bets": bets,
        "wins": wins,
        "losses": bets - wins,
        "pushes_excluded": pushes,
        "hit_rate_pct": 100.0 * wins / bets if bets else None,
        "home_or_over_share_pct": 100.0 * float((take & (pred > 0)).sum()) / bets if bets else None,
    }
    inv = bt.inv(dates)
    for label, price in prices.items():
        profit = np.where(win, win_profit(price), np.where(take, -1.0, 0.0))
        if bets == 0:
            out[f"roi_{label}"] = None
            continue
        boot = bt.ratio(inv, profit, take.astype(float))
        out[f"roi_{label}"] = summarize(float(profit.sum() / bets), boot, bets, alphas)
    return out


def mde_pts(n: int, alpha: float, power: float = 0.80) -> float | None:
    from scipy import stats

    if n <= 0:
        return None
    return 100.0 * (stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)) * math.sqrt(0.25 / n)


def holm(pvals: list[float], m: int | None = None) -> list[float]:
    m = m or len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


# ============================================================================================ candidates
@dataclass
class Cand:
    cid: str
    target: str
    market: str
    unit: str
    kind: str  # ridge | gbm | v10
    grids: dict[str, list[str]]
    prior_k: dict[str, int] = field(default_factory=dict)
    minus_baseline: bool = False
    early_only: bool = False
    seasons: list[int] = field(default_factory=list)
    status: str = ""


def build_candidates(rule: dict[str, Any]) -> list[Cand]:
    fams, groups, dc = rule["families"], rule["groups"], rule["design_columns"]
    cohort = rule["cohort"]["seasons"]
    out = []
    for cid in rule["screen_candidates"]:
        target, market, unit = cid.split(":")
        seasons = rule["coverage_restrictions"].get(unit, {}).get("seasons", cohort)
        if unit in fams:
            spec = fams[unit]
            if unit == "V10":
                grids: dict[str, list[str]] = {g: [] for g in spec["grid"]}
                kind = "v10"
            else:
                grids = {g: list(cols) for g, cols in dc[unit][market].items()}
                kind = "ridge"
            out.append(
                Cand(
                    cid,
                    target,
                    market,
                    unit,
                    kind,
                    grids,
                    prior_k=dict(spec.get("prior_k_by_market", {})),
                    minus_baseline="prediction minus baseline" in spec.get("transform", ""),
                    seasons=seasons,
                    status="IMPROVED (existing-feature ladder)",
                )
            )
        elif unit in groups:
            spec = groups[unit]
            out.append(
                Cand(
                    cid,
                    target,
                    market,
                    unit,
                    "ridge",
                    {"single": list(dc[unit][market])},
                    prior_k=dict(spec.get("prior_k_by_market", {})),
                    early_only=unit == "N12",
                    seasons=seasons,
                    status=spec.get("status", ""),
                )
            )
        elif unit in ("J1", "J2"):
            cols: list[str] = []
            for g in sorted(groups):
                cols += [c for c in dc[g][market] if c not in cols]
            out.append(
                Cand(
                    cid,
                    target,
                    market,
                    unit,
                    "ridge" if unit == "J1" else "gbm",
                    {"single": cols},
                    prior_k=dict(rule["joint"]["prior_k_by_market"]),
                    seasons=cohort,
                    status="joint (charges union prior K)",
                )
            )
        else:
            raise ValueError(f"unknown candidate unit {unit}")
    return out


def baseline_col(target: str, market: str) -> str:
    if target == "a":
        return "served_mu_margin" if market in ("spread", "moneyline") else "served_mu_total"
    return "line_spread_home" if market == "spread" else "line_total"


def y_col(target: str, market: str) -> str:
    return f"y_{target}_{'spread' if market == 'moneyline' else market}"


def eligible(df: pd.DataFrame, c: Cand) -> np.ndarray:
    need = {
        ("a", "spread"): ["served_mu_margin", "served_scale_margin", "served_dist", "line_spread_home"],
        ("a", "moneyline"): ["served_mu_margin", "served_scale_margin", "served_dist"],
        ("a", "total"): ["served_mu_total", "served_scale_total", "served_dist_total", "line_total"],
        ("b", "spread"): ["line_spread_home"],
        ("b", "total"): ["line_total"],
    }[(c.target, c.market)]
    ok = df[need].notna().all(axis=1).to_numpy() & df[y_col(c.target, c.market)].notna().to_numpy()
    ok &= df["season"].isin(c.seasons).to_numpy()
    if c.early_only:
        ok &= df["early28"].to_numpy(bool)
    return ok


def design(df: pd.DataFrame, cols: list[str], c: Cand, market: str) -> tuple[np.ndarray, list[str]]:
    """group_transform: (_h, _a) pairs -> home - away (spread) / home + away (total); prediction-minus-baseline
    families subtract the baseline ((a) served, (b) closing line)."""
    base = df[baseline_col(c.target, market)].to_numpy(float)
    mats, names, seen = [], [], set()
    for col in cols:
        if col in seen:
            continue
        stem = col[:-2]
        if col.endswith(("_h", "_a")) and f"{stem}_h" in cols and f"{stem}_a" in cols:
            h, a = df[f"{stem}_h"].to_numpy(float), df[f"{stem}_a"].to_numpy(float)
            v, name = (h - a, f"{stem}_diff") if market == "spread" else (h + a, f"{stem}_sum")
            seen |= {f"{stem}_h", f"{stem}_a"}
        else:
            v, name = df[col].to_numpy(float), col
            seen.add(col)
        if c.minus_baseline and not col.startswith("miss_"):
            v = v - base
        mats.append(v)
        names.append(name)
    return (np.column_stack(mats) if mats else np.zeros((len(df), 0))), names


@dataclass
class Scaler:
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scaler:
        with np.errstate(invalid="ignore"), _quiet():
            mu = np.nanmean(x, axis=0) if len(x) else np.zeros(x.shape[1])
            sd = np.nanstd(x, axis=0) if len(x) else np.ones(x.shape[1])
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        return cls(mu, sd)

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        return np.where(np.isnan(z), 0.0, z)


class _quiet:
    def __enter__(self) -> None:
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a: object) -> None:
        self._w.__exit__(*a)


@dataclass
class Fit:
    scaler: Scaler
    ymean: float
    beta: np.ndarray | None = None
    model: Any = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = self.scaler.transform(x)
        if self.model is not None:
            return self.model.predict(z)
        return self.ymean + z @ self.beta


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> Fit:
    sc = Scaler.fit(x)
    z = sc.transform(x)
    ym = float(y.mean())
    beta = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - ym))
    return Fit(sc, ym, beta=beta)


def fit_gbm(x: np.ndarray, y: np.ndarray, params: dict[str, Any]) -> Fit:
    from sklearn.ensemble import HistGradientBoostingRegressor

    sc = Scaler.fit(x)
    kw = {k: v for k, v in params.items() if k != "class"}
    model = HistGradientBoostingRegressor(**kw).fit(sc.transform(x), y)
    return Fit(sc, float(y.mean()), model=model)


def fit_v10(p: np.ndarray, o: np.ndarray, how: str) -> Callable[[np.ndarray], np.ndarray]:
    if how == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, o)
        return lambda q: np.asarray(iso.predict(q), float)
    from sklearn.linear_model import LogisticRegression

    def feats(q: np.ndarray) -> np.ndarray:
        q = np.clip(q, EPS, 1 - EPS)
        return np.column_stack([np.log(q), -np.log(1 - q)])

    lr = LogisticRegression(penalty=None, max_iter=1000).fit(feats(p), o.astype(int))
    return lambda q: lr.predict_proba(feats(q))[:, 1]


# ============================================================================================ scoring
@dataclass
class Rows:
    """One candidate's rows in one window: residual y, baseline pieces and (for v10) probabilities."""

    df: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    dates: np.ndarray


def window_rows(df: pd.DataFrame, c: Cand, cols: list[str], window: str, market: str | None = None) -> Rows:
    m = market or c.market
    sub = df.loc[eligible(df, c) & (df["window"] == window).to_numpy()]
    x, _ = design(sub, cols, c, "spread" if m == "moneyline" else m)
    return Rows(sub, x, sub[y_col(c.target, m)].to_numpy(float), sub["game_date"].to_numpy())


def served_prob(
    sub: pd.DataFrame, market: str, adj: np.ndarray, base_shift: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p_base, p_cand, outcome mask-valid) for target (a). Outcome labels = RAW served + residual, never
    shifted. ``base_shift`` moves only the baseline mean (amended rule: served + train mean residual);
    ``base_shift=0`` gives the raw served probability (V10 calibrator input, descriptive rows)."""
    if market == "moneyline":
        mu, sc, dist = (sub[k].to_numpy() for k in ("served_mu_margin", "served_scale_margin", "served_dist"))
        mu = mu.astype(float)
        actual = mu + sub["y_a_spread"].to_numpy(float)
        o = (actual > 0).astype(float)
        return p_home_from_margin(mu + base_shift, sc, dist), p_home_from_margin(mu + adj, sc, dist), o
    if market == "spread":
        mu, sc, dist, line = (
            sub[k].to_numpy()
            for k in ("served_mu_margin", "served_scale_margin", "served_dist", "line_spread_home")
        )
        actual = mu.astype(float) + sub["y_a_spread"].to_numpy(float)
    else:
        mu, sc, dist, line = (
            sub[k].to_numpy()
            for k in ("served_mu_total", "served_scale_total", "served_dist_total", "line_total")
        )
        actual = mu.astype(float) + sub["y_a_total"].to_numpy(float)
    line, mu = line.astype(float), mu.astype(float)
    o = np.where(actual > line, 1.0, np.where(actual < line, 0.0, np.nan))
    return p_above_line(mu + base_shift, sc, line, dist), p_above_line(mu + adj, sc, line, dist), o


def prob_metrics(
    bt: Boot, dates: np.ndarray, pb: np.ndarray, pc: np.ndarray, o: np.ndarray, alphas=None
) -> dict:
    ok = ~np.isnan(o)
    return {
        "brier": mean_stat(bt, dates[ok], brier_diff(pb[ok], pc[ok], o[ok]), alphas),
        "logloss": mean_stat(bt, dates[ok], logloss_diff(pb[ok], pc[ok], o[ok]), alphas),
    }


def primary_name(c: Cand, market: str | None = None) -> str:
    m = market or c.market
    if c.target == "b":
        return "mse_delta"
    if c.kind == "v10" or m == "moneyline":
        return {"spread": "cover_brier", "total": "over_brier", "moneyline": "ml_brier"}[m]
    return "mae"


def predict_cand(c: Cand, fit: Any, rows: Rows, market: str) -> np.ndarray:
    """(a) adjustment to the served mean / (b) adjusted prediction minus line; v10 -> calibrated prob."""
    if c.kind == "v10":
        pb, _, _ = served_prob(rows.df, market, np.zeros(len(rows.y)))
        return fit(pb)
    return fit.predict(rows.x)


def fit_cand(c: Cand, df: pd.DataFrame, grid: str, alpha: float | None, rule: dict[str, Any]) -> Any:
    tr = window_rows(df, c, c.grids[grid], "train")
    if c.kind == "v10":
        pb, _, o = served_prob(tr.df, c.market, np.zeros(len(tr.y)))
        ok = ~np.isnan(o)
        return fit_v10(pb[ok], o[ok], grid)
    if c.kind == "gbm":
        return fit_gbm(tr.x, tr.y, rule["estimators"]["gbm"])
    return fit_ridge(tr.x, tr.y, float(alpha))


def point_primary(c: Cand, rows: Rows, pred: np.ndarray, market: str, base_const: float) -> float:
    """Validation point improvement vs the baseline: (b) line + train mean residual; (a) amended rule:
    served + train mean residual (``base_const``), never the raw served number."""
    y = rows.y
    if c.target == "b":
        return float(((y - base_const) ** 2 - (y - pred) ** 2).mean()) if len(y) else float("nan")
    name = primary_name(c, market)
    if name == "mae":
        return float((np.abs(y - base_const) - np.abs(y - pred)).mean()) if len(y) else float("nan")
    if c.kind == "v10":
        pb = served_prob(rows.df, market, np.zeros(len(y)), base_const)[0]
        _, _, o = served_prob(rows.df, market, np.zeros(len(y)))
        pc = pred
    else:
        pb, pc, o = served_prob(rows.df, market, pred, base_const)
    ok = ~np.isnan(o)
    return float(brier_diff(pb[ok], pc[ok], o[ok]).mean()) if ok.any() else float("nan")


@dataclass
class Choice:
    grid: str
    alpha: float | None
    fit: Any
    val_point: float


def choose(c: Cand, df: pd.DataFrame, rule: dict[str, Any], base_const: float) -> Choice:
    """Grid value (and ridge alpha) chosen on the validation primary-metric point estimate."""
    best: Choice | None = None
    alphas: list[float | None] = (
        [float(a) for a in rule["estimators"]["ridge"]["alpha_grid"]] if c.kind == "ridge" else [None]
    )
    for grid in c.grids:
        va = window_rows(df, c, c.grids[grid], "validation")
        for alpha in alphas:
            fit = fit_cand(c, df, grid, alpha, rule)
            pt = point_primary(c, va, predict_cand(c, fit, va, c.market), c.market, base_const)
            if best is None or (not math.isnan(pt) and (math.isnan(best.val_point) or pt > best.val_point)):
                best = Choice(grid, alpha, fit, pt)
    assert best is not None
    return best


def train_const(df: pd.DataFrame, c: Cand) -> float:
    """Train-window mean residual on the candidate's own eligible train rows: the baseline intercept for
    BOTH targets ((b) line-only; (a) amended rule: served + this constant). For ridge / GBM it equals the
    fit's own intercept (``Fit.ymean``: same rows), so a target (a) pass must come from the features."""
    tr = window_rows(df, c, [], "train")
    return float(tr.y.mean()) if len(tr.y) else 0.0


def score(
    c: Cand,
    ch: Choice,
    df: pd.DataFrame,
    window: str,
    bt: Boot,
    rule: dict[str, Any],
    base_const: float,
    alphas: dict[str, float] | None = None,
    threshold: float | None = None,
    full: bool = True,
    market: str | None = None,
    sigmas: tuple[float, float] = (1.0, 1.0),
) -> dict[str, Any]:
    """Every metric of one candidate on one window, deltas vs the baseline on identical rows.

    Target (a), amended rule: the baseline is served + the train-window mean residual (``base_const``) for
    the mean, the cover / over and the moneyline probabilities alike; deltas against the RAW served number
    are reported only in the descriptive ``vs_raw_served`` / ``intercept_vs_raw_served`` blocks."""
    m = market or c.market
    rows = window_rows(df, c, c.grids[ch.grid], window, m)
    y, dates = rows.y, rows.dates
    pred = predict_cand(c, ch.fit, rows, m)
    out: dict[str, Any] = {"n_rows": len(y), "n_dates": len(set(dates.tolist()))}
    if c.target == "a":
        k0, z0 = base_const, np.zeros(len(y))
        fit_ym = getattr(ch.fit, "ymean", None)
        if fit_ym is not None and not math.isclose(fit_ym, k0, rel_tol=1e-9, abs_tol=1e-9):
            raise AssertionError(f"{c.cid}: baseline intercept {k0} != fit intercept {fit_ym} (row mismatch)")
        if c.kind == "v10":
            prim = primary_name(c, m)
            pb = served_prob(rows.df, m, z0, k0)[0]
            praw, _, o = served_prob(rows.df, m, z0)
            pm = prob_metrics(bt, dates, pb, pred, o, alphas)
            out[prim] = pm["brier"]
            out[prim.replace("brier", "logloss")] = pm["logloss"]
            raw = {prim: prob_metrics(bt, dates, praw, pred, o)["brier"]}
            icpt = {prim: prob_metrics(bt, dates, praw, pb, o)["brier"]}
        else:
            e0 = y - k0
            key = {"spread": "cover", "total": "over", "moneyline": "ml"}[m]
            out["mae"] = mean_stat(bt, dates, np.abs(e0) - np.abs(y - pred), alphas)
            if full:
                out["rmse"] = rmse_stat(bt, dates, e0, y - pred)
            pb, pc, o = served_prob(rows.df, m, pred, k0)
            praw = served_prob(rows.df, m, z0)[0]
            pm = prob_metrics(bt, dates, pb, pc, o, alphas)
            out[f"{key}_brier"], out[f"{key}_logloss"] = pm["brier"], pm["logloss"]
            if m == "spread" and full:
                pb2, pc2, o2 = served_prob(rows.df, "moneyline", pred, k0)
                ml = prob_metrics(bt, dates, pb2, pc2, o2, alphas)
                out["ml_brier"], out["ml_logloss"] = ml["brier"], ml["logloss"]
            raw = {
                "mae": mean_stat(bt, dates, np.abs(y) - np.abs(y - pred)),
                f"{key}_brier": prob_metrics(bt, dates, praw, pc, o)["brier"],
            }
            icpt = {
                "mae": mean_stat(bt, dates, np.abs(y) - np.abs(e0)),
                f"{key}_brier": prob_metrics(bt, dates, praw, pb, o)["brier"],
            }
        out["vs_raw_served"] = raw  # descriptive only: candidate vs the raw served number
        out["intercept_vs_raw_served"] = icpt  # descriptive only: the baseline intercept's own gain
        out["baseline_train_mean_residual"] = k0
    else:
        base = np.full(len(y), base_const)
        out["mse_delta"] = mean_stat(bt, dates, (y - base) ** 2 - (y - pred) ** 2, alphas)
        if full:
            out["mse_baseline"] = float(((y - base) ** 2).mean()) if len(y) else None
            out["slope"] = slope_stat(bt, dates, pred, y) if len(y) else None
            sig_c, sig_b = sigmas
            from scipy import stats

            o = np.where(y > 0, 1.0, np.where(y < 0, 0.0, np.nan))
            pm = prob_metrics(
                bt, dates, 1 - stats.norm.cdf(-base / sig_b), 1 - stats.norm.cdf(-pred / sig_c), o, alphas
            )
            out["cover_brier"] = pm["brier"]
        prices = {
            "taker": rule["price"]["taker_price_cents"][m] / 100.0,
            "maker": rule["price"]["maker_reference_cents"][m] / 100.0,
        }
        thresholds = rule["betting"]["bet_threshold_grid_points"] if threshold is None else [threshold]
        out["side"] = {str(t): side_record(bt, dates, pred, y, float(t), prices, alphas) for t in thresholds}
    return out


def choose_threshold(side: dict[str, Any], min_bets: int = 200) -> float:
    """Validation ROI at the taker price among thresholds with >= min_bets; ties -> larger; none -> 2.0."""
    best_t, best_r = None, None
    for t_s, rec in side.items():
        t = float(t_s)
        if rec["bets"] < min_bets or rec["roi_taker"] is None:
            continue
        r = rec["roi_taker"]["point"]
        if best_r is None or r > best_r or (r == best_r and t > best_t):
            best_t, best_r = t, r
    return 2.0 if best_t is None else best_t


def sigma_attrs(c: Cand, ch: Choice, df: pd.DataFrame, base_const: float) -> tuple[float, float]:
    if c.target != "b":
        return 1.0, 1.0
    tr = window_rows(df, c, c.grids[ch.grid], "train")
    pred = predict_cand(c, ch.fit, tr, c.market)
    sc = float(np.sqrt(np.mean((tr.y - pred) ** 2))) if len(tr.y) else 1.0
    sb = float(np.std(tr.y - base_const)) if len(tr.y) else 1.0
    return max(sc, EPS), max(sb, EPS)


def add_window(df: pd.DataFrame, rule: dict[str, Any]) -> pd.DataFrame:
    vs, hs = rule["split"]["validation_start"], rule["split"]["holdout_start"]
    df = df.copy()
    df["window"] = [lc.cohort_of(str(d), vs, hs) for d in df["game_date"]]
    return df


def run_screen(
    rule: dict[str, Any], df: pd.DataFrame, full: bool = True, cands: list[Cand] | None = None
) -> dict[str, Any]:
    """Fit on train, choose on validation, score validation; shortlist mechanically."""
    cands = cands if cands is not None else build_candidates(rule)
    bs = rule["holdout"]["bootstrap"]
    val = df[df["window"] == "validation"]
    bt = Boot(val["game_date"], bs["resamples"], bs["seed"])
    entries: list[dict[str, Any]] = []
    for c in cands:
        base_const = train_const(df, c)
        ch = choose(c, df, rule, base_const)
        sig_c, sig_b = sigma_attrs(c, ch, df, base_const)
        res = score(c, ch, df, "validation", bt, rule, base_const, full=full, sigmas=(sig_c, sig_b))
        threshold = choose_threshold(res["side"]) if c.target == "b" else None
        prim = primary_name(c)
        e = {
            "id": c.cid,
            "cell": f"{c.target}:{c.market}",
            "unit": c.unit,
            "kind": c.kind,
            "status": c.status,
            "grid": ch.grid,
            "alpha": ch.alpha,
            "threshold": threshold,
            "base_const": base_const,
            "sigma_cand": sig_c,
            "sigma_base": sig_b,
            "n_design_cols": len(
                design(df.iloc[:1], c.grids[ch.grid], c, "spread" if c.market == "moneyline" else c.market)[1]
            ),
            "prior_k": c.prior_k,
            "primary_metric": prim,
            "primary": res[prim],
            "metrics": res,
            "is_screen_test": True,
        }
        if full:
            e["splits"] = splits(c, ch, df, bt, base_const, prim)
        entries.append(e)
        if full and c.target == "a" and c.market == "spread" and c.kind != "v10":
            ml = res["ml_brier"]
            entries.append(
                {
                    **{
                        k: e[k]
                        for k in (
                            "unit",
                            "kind",
                            "status",
                            "grid",
                            "alpha",
                            "base_const",
                            "n_design_cols",
                            "prior_k",
                        )
                    },
                    "id": f"a:moneyline:{c.unit}@spread-fit",
                    "cell": "a:moneyline",
                    "source_id": c.cid,
                    "threshold": None,
                    "primary_metric": "ml_brier",
                    "primary": ml,
                    "is_screen_test": False,
                }
            )
    tests = [e for e in entries if e["is_screen_test"]]
    adj = holm([e["primary"]["p_one_sided"] for e in tests])
    for e, a in zip(tests, adj, strict=True):
        e["holm_p"] = a
    return {
        "entries": entries,
        "shortlist": shortlist(entries, rule),
        "n_screen_tests": len(tests),
        "validation_dates": len(bt.days),
    }


def splits(c: Cand, ch: Choice, df: pd.DataFrame, bt: Boot, base_const: float, prim: str) -> dict[str, Any]:
    """Descriptive per-season and pre-registered subgroup splits of the primary metric (validation)."""
    rows = window_rows(df, c, c.grids[ch.grid], "validation")
    pred = predict_cand(c, ch.fit, rows, c.market)
    y, dates, sub = rows.y, rows.dates, rows.df
    if c.target == "b":
        diff = (y - base_const) ** 2 - (y - pred) ** 2
        ok = np.ones(len(y), bool)
    elif prim == "mae":
        diff, ok = np.abs(y - base_const) - np.abs(y - pred), np.ones(len(y), bool)
    else:
        if c.kind == "v10":
            pb = served_prob(sub, c.market, np.zeros(len(y)), base_const)[0]
            _, _, o = served_prob(sub, c.market, np.zeros(len(y)))
            pc = pred
        else:
            pb, pc, o = served_prob(sub, c.market, pred, base_const)
        ok = ~np.isnan(o)
        diff = np.where(ok, brier_diff(pb, pc, np.nan_to_num(o)), 0.0)
    groups = {f"season_{s}": sub["season"].to_numpy() == s for s in sorted(sub["season"].unique())}
    groups["early28"] = sub["early28"].to_numpy(bool)
    groups["not_early28"] = ~sub["early28"].to_numpy(bool)
    for tp in ("HH", "HL", "LL"):
        groups[f"tier_{tp}"] = sub["tier_pair"].to_numpy() == tp
    return {k: _brief(mean_stat(bt, dates[m & ok], diff[m & ok])) for k, m in groups.items()}


def _brief(s: dict[str, Any]) -> dict[str, Any]:
    return {k: s[k] for k in ("n", "point", "ci95")}


def shortlist(entries: list[dict[str, Any]], rule: dict[str, Any]) -> list[dict[str, Any]]:
    """Per cell at most 3 with plain 95% validation LB > 0; ranking per rule.shortlist.ranking."""
    cap = 3
    ranking = rule["shortlist"]["ranking"]
    out: list[dict[str, Any]] = []
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        lb = e["primary"]["ci95"][0]
        if lb is not None and not math.isnan(lb) and lb > 0:
            by_cell[e["cell"]].append(e)
    for cell in sorted(by_cell):
        key = cell.replace(":", "_")
        # only the mixed-metric cells rank by improvement / SE; a bare "SE" test also matches "MSE delta"
        by_se = "divided by" in ranking.get(key, "")

        def rank(e: dict[str, Any], by_se: bool = by_se) -> float:
            p = e["primary"]
            return p["point"] / p["se"] if by_se and p["se"] and p["se"] > 0 else p["point"]

        ranked = sorted(by_cell[cell], key=lambda e: (-rank(e), e["n_design_cols"], e["id"]))
        for e in ranked[:cap]:
            out.append(
                {
                    "id": e["id"],
                    "cell": cell,
                    "source_id": e.get("source_id", e["id"]),
                    "grid": e["grid"],
                    "alpha": e["alpha"],
                    "threshold": e.get("threshold"),
                    "primary_metric": e["primary_metric"],
                    "rank_value": rank(e),
                }
            )
    if len(out) > rule["shortlist"]["max"]:
        raise AssertionError("shortlist exceeds the rule maximum")
    return out


# ============================================================================================ holdout
def read_log_has(path: Path, sha: str) -> bool:
    if not path.exists():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and json.loads(line).get("rule_sha256") == sha:
            return True
    return False


def append_read_log(path: Path, entry: dict[str, Any]) -> None:
    if read_log_has(path, entry["rule_sha256"]):
        refuse("a holdout read under this rule sha is already logged (one-shot holdout)")
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def cell_alpha(rule: dict[str, Any], prior_k: dict[str, int], market: str) -> float:
    return 0.05 / (int(rule["holdout"]["k_holdout"]) + int(prior_k.get(market, 0)))


def run_holdout(
    rule: dict[str, Any],
    sha: str,
    df: pd.DataFrame,
    screen: dict[str, Any],
    read_log: Path,
    log_extra: dict[str, Any],
    outcome_join: Callable[[pd.DataFrame], pd.DataFrame],
) -> dict[str, Any]:
    """Append the read-log line, THEN join train + holdout outcomes and score the shortlist once."""
    if screen.get("rule_sha256") != sha:
        refuse("validation_screen.json was produced under a different rule sha")
    sl = screen["shortlist"]
    append_read_log(
        read_log,
        {
            "rule_sha256": sha,
            "kind": "holdout",
            "shortlist": [s["id"] for s in sl],
            "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            **log_extra,
        },
    )
    k_h = int(rule["holdout"]["k_holdout"])
    cells = [f"a:{m}" for m in rule["shortlist"]["cells"]["a"]] + [
        f"b:{m}" for m in rule["shortlist"]["cells"]["b"]
    ]
    out: dict[str, Any] = {
        "rule_sha256": sha,
        "shortlist": sl,
        "k_holdout": k_h,
        "n_by_candidate": {},
        "verdicts": {"a": {}, "b": {}},
        "ablations": {},
        "results": {},
    }
    if not sl:
        for cell in cells:
            t, m = cell.split(":")
            out["verdicts"][t][m] = {
                "verdict": "NO-IMPROVEMENT" if t == "a" else "NO-GO",
                "reason": "empty shortlist: not scored",
            }
        out["holdout_rows_loaded"] = 0
        return out
    joined = outcome_join(df)
    out["holdout_rows_loaded"] = int((joined["window"] == "holdout").sum())
    out["rows_2027_reaching_outcome_join"] = int((joined["season"] >= lc.LOCK_SEASON_MIN).sum())
    bs = rule["holdout"]["bootstrap"]
    bt = Boot(joined.loc[joined["window"] == "holdout", "game_date"], bs["resamples"], bs["seed"])
    cand_by_id = {c.cid: c for c in build_candidates(rule)}
    pvals = []
    for s in sl:
        c = cand_by_id[s["source_id"]]
        market = s["cell"].split(":")[1]
        alpha = cell_alpha(rule, c.prior_k, market)
        base_const = train_const(joined, c)
        fit = fit_cand(c, joined, s["grid"], s["alpha"], rule)
        ch = Choice(s["grid"], s["alpha"], fit, float("nan"))
        sig_c, sig_b = sigma_attrs(c, ch, joined, base_const)
        res = score(
            c,
            ch,
            joined,
            "holdout",
            bt,
            rule,
            base_const,
            alphas={"adj": alpha},
            threshold=s["threshold"],
            market=market,
            sigmas=(sig_c, sig_b),
        )
        res["alpha_one_sided"] = alpha
        out["results"][s["id"]] = res
        out["n_by_candidate"][s["id"]] = res["n_rows"]
        prim = s["primary_metric"]
        pvals.append(res[prim]["p_one_sided"])
        if c.unit in ("J1", "J2"):
            out["ablations"][s["id"]] = ablations(c, ch, joined, bt, rule, base_const, market, prim)
    for s, hp in zip(sl, holm(pvals, m=k_h), strict=True):
        r = out["results"][s["id"]]
        r["holm_p_kh"] = hp
        r["bonferroni_p"] = min(1.0, r[s["primary_metric"]]["p_one_sided"] / r["alpha_one_sided"] * 0.05)
    for cell in cells:
        t, m = cell.split(":")
        mine = [s for s in sl if s["cell"] == cell]
        if not mine:
            out["verdicts"][t][m] = {
                "verdict": "NO-IMPROVEMENT" if t == "a" else "NO-GO",
                "reason": "nothing shortlisted in this cell",
            }
            continue
        passes, details = [], {}
        for s in mine:
            r = out["results"][s["id"]]
            if t == "a":
                # moneyline cell: moneyline Brier only (conservative reading of rule holdout.a_pass)
                keys = (
                    ["ml_brier"]
                    if m == "moneyline"
                    else [k for k in ("mae", "cover_brier" if m == "spread" else "over_brier") if k in r]
                )
                ok = any(r[k].get("lb_adj", float("nan")) > 0 for k in keys)
                details[s["id"]] = {
                    "pass": ok,
                    "baseline": "served + train-window mean residual (amended rule)",
                    "lb_adj": {k: r[k].get("lb_adj") for k in keys},
                    "vs_raw_served_point_descriptive": {
                        k: v.get("point") for k, v in r.get("vs_raw_served", {}).items()
                    },
                }
            else:
                side = r["side"][str(float(s["threshold"]))]
                roi_lb = side["roi_taker"]["lb_adj"] if side["roi_taker"] else float("nan")
                ok = roi_lb > 0 and r["mse_delta"]["lb_adj"] > 0
                details[s["id"]] = {
                    "pass": ok,
                    "roi_taker_lb_adj": roi_lb,
                    "mse_delta_lb_adj": r["mse_delta"]["lb_adj"],
                }
            passes.append(ok)
        if t == "a":
            v = "IMPROVES-MODEL" if any(passes) else "NO-IMPROVEMENT"
        else:
            v = "GO-PROVISIONAL" if any(passes) else "NO-GO"
        out["verdicts"][t][m] = {"verdict": v, "candidates": details}
    return out


def ablations(
    c: Cand,
    ch: Choice,
    df: pd.DataFrame,
    bt: Boot,
    rule: dict[str, Any],
    base_const: float,
    market: str,
    prim: str,
) -> dict[str, Any]:
    """Drop-one-group refits of a joint model (descriptive, no verdict): holdout primary improvement."""
    out: dict[str, Any] = {}
    dc = rule["design_columns"]
    full_cols = c.grids[ch.grid]
    for g in sorted(rule["groups"]):
        drop = set(dc[g][c.market])
        cols = [x for x in full_cols if x not in drop]
        c2 = Cand(
            c.cid + f"-minus-{g}",
            c.target,
            c.market,
            c.unit,
            c.kind,
            {"single": cols},
            prior_k=c.prior_k,
            seasons=c.seasons,
        )
        fit = fit_cand(c2, df, "single", ch.alpha, rule)
        res = score(
            c2,
            Choice("single", ch.alpha, fit, float("nan")),
            df,
            "holdout",
            bt,
            rule,
            base_const,
            threshold=2.0,
            full=False,
            market=market,
        )
        out[g] = _brief(res[prim])
    return out


# ============================================================================================ card
AMERICAN = r"(?<![\d.])[+-]\d{3}(?![\d.])"


def _f(x: Any, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _ci(s: dict[str, Any] | None, nd: int = 4) -> str:
    if not s:
        return "n/a"
    return f"{_f(s['point'], nd)} [{_f(s['ci95'][0], nd)}, {_f(s['ci95'][1], nd)}]"


# The stop under the superseded rule (commit fdcdbeb4): constants, because the new plumbing run overwrites
# shuffled_plumbing.json and the seed-1 diagnostic JSON is gitignored.
PRIOR_STOP: dict[str, Any] = {
    "rule_sha256": "f03973e4968c3c291bb83f7e593ceb0303f1919d3d90602c53d559aa0d1d0faf",
    "commit": "fdcdbeb4",
    "share_pct_by_seed": {"1": 24.7, "2": 21.6, "3": 24.7, "4": 26.8, "5": 24.7},
    "a_total_lb_pos_by_seed": [22, 21, 22, 21, 21],
    "a_total_tests": 24,
    "other_lb_pos": (12, 365),
    "train_mean_residual_total": -1.79,
    "intercept_only_val_mae_gain": (0.101, 0.060, 0.144),
    "excess_lb_pos": (0, 23),
}


def amendment_lines() -> list[str]:
    ps = PRIOR_STOP
    g = ps["intercept_only_val_mae_gain"]
    return [
        "## Rule amendment (POST-HOC for train and validation; clean for the holdout)",
        "",
        (
            f"The first plumbing run under rule `{ps['rule_sha256'][:12]}...` (commit {ps['commit']}) stopped at "
            "LEAK_SUSPECT: share of candidates with plain 95% LB > 0 per seed "
            + ", ".join(f"{k}: {v}%" for k, v in ps["share_pct_by_seed"].items())
            + f" (stop above {LEAK_SHARE:.0%}). The a:total cell had "
            + ", ".join(str(x) for x in ps["a_total_lb_pos_by_seed"])
            + f" of {ps['a_total_tests']} per seed; every other cell together {ps['other_lb_pos'][0]} of "
            f"{ps['other_lb_pos'][1]} candidate-seeds."
        ),
        (
            "Diagnosis: a baseline-intercept asymmetry on the total cell, not feature leakage. Each target (a) "
            "candidate is a ridge with an intercept (the train mean residual) while the baseline was the raw served "
            "number; the within-date shuffle keeps the residual mean, so a served-total bias survives it. Train mean "
            f"residual of served totals {ps['train_mean_residual_total']} points; the intercept-only reference "
            f"improved validation MAE by {g[0]:.3f} [{g[1]:.3f}, {g[2]:.3f}] points (seed 1, shuffled); "
            f"{ps['excess_lb_pos'][0]} of {ps['excess_lb_pos'][1]} ridge candidates had an excess over "
            "intercept-only with a plain 95% LB above 0. This was seen on shuffled data and the train / validation "
            "windows only, never on the holdout."
        ),
        (
            "Amendment (operator option 1): the target (a) baseline is served + the train-window mean residual, "
            "the same train-only intercept the candidates get, for the spread, total and moneyline cells. K and "
            "every prior-read charge are unchanged. This amendment is POST-HOC with respect to the train and "
            "validation windows: their outcomes were joined under the superseded sha and the amendment was "
            "motivated by what that run showed. It is clean for the locked holdout: no holdout outcome was loaded "
            "and no read_log.jsonl line exists under the superseded sha, so the holdout read below is the first "
            "and only one."
        ),
        "",
    ]


def plumbing_table(plumbing: dict[str, Any], rule: dict[str, Any]) -> list[str]:
    if not plumbing.get("detail"):
        return []
    cells = plumbing_by_cell(plumbing, rule)
    seeds = sorted(plumbing["detail"])
    L = ["| cell | tests | LB > 0 per seed |", "|---|---|---|"]
    for cell, d in sorted(cells.items()):
        L.append(f"| {cell} | {d['tests']} | " + ", ".join(str(d["lb_pos_by_seed"][x]) for x in seeds) + " |")
    return [*L, ""]


def candidate_verdict_lines(holdout: dict[str, Any]) -> list[str]:
    """Per-candidate holdout verdict detail (render only, from holdout.json): which verdict metric cleared its
    K-adjusted bound, and, descriptively, whether the same metric's plain 95% CI against the RAW served number
    also clears 0 (target (a)); target (b) ROI and MSE bounds."""
    L = [
        (
            "Per-candidate holdout verdicts (a pass needs the K-adjusted LB of a verdict metric above 0; the "
            "raw-served column is descriptive and carries no verdict):"
        ),
        "",
        "| id | pass | verdict metrics: K-adjusted LB | raw-served plain 95% CI of the passing metrics |",
        "|---|---|---|---|",
    ]
    for t in ("a", "b"):
        for v in holdout["verdicts"][t].values():
            for cid, d in (v.get("candidates") or {}).items():
                r = holdout["results"][cid]
                if t == "a":
                    lbs = "; ".join(f"{k} {_f(x)}" for k, x in d["lb_adj"].items())
                    passing = [k for k, x in d["lb_adj"].items() if x is not None and x > 0]
                    raw = r.get("vs_raw_served") or {}
                    rob = "; ".join(f"{k} {_ci(raw.get(k))}" for k in passing) or "n/a"
                else:
                    lbs = f"taker ROI {_f(d['roi_taker_lb_adj'])}; mse_delta {_f(d['mse_delta_lb_adj'])}"
                    rob = "n/a (target b)"
                L.append(f"| {cid} | {'PASS' if d['pass'] else 'no'} | {lbs} | {rob} |")
    return L


def render_card(rule: dict[str, Any], sha: str, plumbing: dict, screen: dict, holdout: dict) -> str:
    k_h = rule["holdout"]["k_holdout"]
    L = [
        "# NCAAB feature lab card (quick 261127-2zu, Task 2)",
        "",
        (
            f"Rule `{rule['id']}` sha256 `{sha}` (amended rule, commit {RULE_COMMIT}; supersedes "
            f"`{PRIOR_STOP['rule_sha256'][:12]}...`). Research only; no serving change, no promotion. Prices in "
            "cents or percent only."
        ),
        "",
        "## Verdicts",
        "",
        "| target | market | verdict |",
        "|---|---|---|",
    ]
    for t in ("a", "b"):
        for m, v in holdout["verdicts"][t].items():
            L.append(f"| {t} | {m} | {v['verdict']} |")
    L += [
        "",
        (
            "Target (a) = our served number (v7 spread, v6/v7-export total, v7m moneyline) moved toward the outcome. "
            "Under the amended rule every target (a) delta is against a BIAS-CORRECTED served baseline: served + "
            "the train-window mean residual on the candidate's own train rows (the same intercept the candidate "
            "fits), for MAE, RMSE, cover / over Brier and moneyline Brier alike. Deltas against the raw served "
            "number are descriptive only. Any IMPROVES-MODEL is PROVISIONAL like any GO."
        ),
        (
            "Target (b) = an edge against the ESPN closing line at the pinned taker price "
            f"({rule['price']['taker_price_cents']['spread']:.3f}c all-in: {rule['price']['ask_median_cents']['spread']:.1f}c "
            "median ask + taker fee)."
        ),
        (
            "Any GO is PROVISIONAL: the holdout (from 2025-02-09) lies inside 2024-25 / 2025-26, windows earlier grids "
            "read. Confirmation needs the sealed 2026-27 forward check, not before 2027-04-15 without an operator "
            "go-ahead."
        ),
        "",
        "## Multiplicity",
        "",
        f"- Screen: {screen['n_screen_tests']} validation tests (shortlist only, Holm p reported, no verdict).",
        (
            f"- Holdout: K_h = {k_h} fixed Bonferroni denominator, one-sided alpha 0.05/{k_h}; ALREADY-TESTED "
            "families and the joint models use 0.05/(15 + prior K): joint K 30 spread, 29 total, 14 moneyline."
        ),
        (
            "- Prior reads charged: 1m8 ncaab-residual-rule-1 (K 9 per market); protocol 261120 (K 21 spread / 20 "
            "total / 14 moneyline)."
        ),
        (
            "- Bootstrap: day-clustered, 4000 resamples, seed 17. The adjusted bound rests on about 13 (0.05/15) "
            "down to about 4 (0.05/45) tail draws."
        ),
        "",
        *amendment_lines(),
        "## Shuffled plumbing (amended rule)",
        "",
        f"Verdict: **{plumbing['verdict']}**. Residual targets permuted within game date, seeds "
        f"{plumbing['seeds']}; share of candidates with plain 95% LB > 0 per seed: "
        + ", ".join(f"{k}: {v:.3f}" for k, v in plumbing["share_lb_pos_by_seed"].items())
        + f" (stop above {LEAK_SHARE:.2f}).",
        "",
        *plumbing_table(plumbing, rule),
        "## Validation shortlist",
        "",
    ]
    if screen["shortlist"]:
        L += ["| id | cell | grid | alpha | threshold | rank value |", "|---|---|---|---|---|---|"]
        for s in screen["shortlist"]:
            L.append(
                f"| {s['id']} | {s['cell']} | {s['grid']} | {s['alpha']} | {s['threshold']} | "
                f"{_f(s['rank_value'])} |"
            )
    else:
        L.append(
            "Empty: no candidate had a plain 95% validation lower bound above 0. The holdout was not scored."
        )
    L += ["", "## One-shot holdout results", ""]
    if holdout["shortlist"]:
        L += [
            "| id | n | primary | point [95% CI] | adj LB | alpha | p | Bonferroni p | Holm p (K 15) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for s in holdout["shortlist"]:
            r = holdout["results"][s["id"]]
            p = r[s["primary_metric"]]
            L.append(
                f"| {s['id']} | {r['n_rows']} | {s['primary_metric']} | {_ci(p)} | {_f(p.get('lb_adj'))} | "
                f"{r['alpha_one_sided']:.5f} | {_f(p['p_one_sided'])} | {_f(r['bonferroni_p'])} | "
                f"{_f(r['holm_p_kh'])} |"
            )
        L += ["", *candidate_verdict_lines(holdout)]
        L += [
            "",
            (
                "Secondary holdout metrics (point [95% CI]; deltas are baseline minus candidate, positive = "
                "candidate better):"
            ),
            "",
        ]
        for s in holdout["shortlist"]:
            r = holdout["results"][s["id"]]
            bits = []
            for k in ("mae", "rmse", "cover_brier", "over_brier", "ml_brier", "mse_delta"):
                if k in r and isinstance(r[k], dict) and "point" in r[k]:
                    bits.append(f"{k} {_ci(r[k])}")
            for k, v in (r.get("vs_raw_served") or {}).items():
                bits.append(f"{k} vs RAW served (descriptive) {_ci(v)}")
            for k, v in (r.get("intercept_vs_raw_served") or {}).items():
                bits.append(f"intercept alone {k} vs RAW served (descriptive) {_ci(v)}")
            if "side" in r:
                for t_s, sd in r["side"].items():
                    roi = sd["roi_taker"]
                    bits.append(
                        f"bets at {t_s} pts: {sd['bets']} ({_f(sd['hit_rate_pct'], 1)}% hit), taker ROI "
                        f"{_ci(roi, 3) if roi else 'n/a'}"
                    )
            L.append(f"- {s['id']}: " + "; ".join(bits))
        if holdout["ablations"]:
            L += ["", "Joint-model drop-one-group ablations (holdout primary improvement, descriptive):", ""]
            for cid, ab in holdout["ablations"].items():
                L.append(f"- {cid}: " + "; ".join(f"-{g} {_ci(v)}" for g, v in ab.items()))
    else:
        L.append(
            "Not scored: empty shortlist. One read_log.jsonl line records the empty shortlist, so the "
            "holdout window is spent for this rule."
        )
    L += [
        "",
        "## Validation screen (primary metric, all tests)",
        "",
        "| id | status | grid | primary | point [95% CI] | p | Holm p |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in screen["entries"]:
        if e["is_screen_test"]:
            L.append(
                f"| {e['id']} | {e['status']} | {e['grid']} | {e['primary_metric']} | {_ci(e['primary'])} | "
                f"{_f(e['primary']['p_one_sided'])} | {_f(e['holm_p'])} |"
            )
    L += [
        "",
        "## MDE at the realised bet counts (one-sided, 80% power, p near 0.5)",
        "",
        "| candidate | threshold | bets | MDE unadjusted (pts) | MDE at K_h 15 (pts) |",
        "|---|---|---|---|---|",
    ]
    for e in screen["entries"]:
        if e["id"].startswith("b:") and e.get("threshold") is not None:
            side = e["metrics"]["side"].get(str(float(e["threshold"])))
            n = side["bets"] if side else 0
            L.append(
                f"| {e['id']} (validation) | {e['threshold']} | {n} | {_f(mde_pts(n, 0.05), 1)} | "
                f"{_f(mde_pts(n, 0.05 / k_h), 1)} |"
            )
    L += [
        "",
        (
            "Break-even hit rate at the taker price is about "
            f"{rule['price']['taker_price_cents']['spread']:.1f}%; an edge GO needs a hit rate several points higher."
        ),
        "",
        "## Coverage restrictions applied",
        "",
        (
            "All groups passed the 90% source-coverage rule in every cohort season (rule coverage_restrictions); "
            "N12 is scored on early28 rows only; target (a) totals use 2023-2026 only (served totals exist there "
            "only). N14 was dropped before the pin (CBBD coaches 404)."
        ),
        "",
        "## Caveats",
        "",
    ]
    L += [f"- {c}" for c in rule["caveats"]]
    L += [
        (
            "- 2019, 2020 and 2022 were protocol 261120's once-only confirmation seasons; they are training rows here, "
            "which spends that window for related candidates."
        ),
        "- Box-score player lists are incomplete in 2019-2023 (N6/N13 use complete sides only).",
        "- ESPN play-by-play and predictor were EXCLUDED (pending an operator decision) and not fetched.",
        (
            "- Target (a) candidates carry a ridge intercept (train mean residual) and, under the amended rule, so "
            "does their baseline; a target (a) pass therefore comes from the features, not from correcting a "
            "served-number bias. The intercept's own gain over the raw served number is reported descriptively."
        ),
        "",
        "## 2026-27 first-sighting step",
        "",
        (
            "Not run: 2026-27 sealed under protocol 261120, and operator rule: no tests on settled 2026-27 games. "
            "The outcome-free flip/drop count is also not computable: the library has no 2026-27 feature rows "
            "(season 2027 excluded)."
        ),
        "",
    ]
    text = "\n".join(L)
    import re

    if re.search(AMERICAN, text):
        raise AssertionError("card contains a signed three-digit price token")
    return text


def render_screen_md(sha: str, screen: dict[str, Any]) -> str:
    L = [
        f"# Validation screen (rule sha256 `{sha}`)",
        "",
        (
            f"{screen['n_screen_tests']} tests; {screen['validation_dates']} validation dates. Deltas are baseline "
            "minus candidate (positive = candidate better). Screen carries no verdict."
        ),
        "",
        "| id | grid | alpha | primary | point [95% CI] | p | Holm p | vs RAW served (descriptive) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in screen["entries"]:
        ex = (e.get("metrics", {}).get("vs_raw_served") or {}).get(e["primary_metric"])
        L.append(
            f"| {e['id']} | {e['grid']} | {e['alpha']} | {e['primary_metric']} | {_ci(e['primary'])} | "
            f"{_f(e['primary']['p_one_sided'])} | {_f(e.get('holm_p'))} | {_ci(ex) if ex else 'n/a'} |"
        )
    L += ["", "## Shortlist", ""]
    L += [f"- {s['id']} ({s['cell']}, rank {_f(s['rank_value'])})" for s in screen["shortlist"]] or [
        "- empty"
    ]
    return "\n".join(L) + "\n"


# ============================================================================================ CLI
def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating | float):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    return o


def write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(obj), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def _pre_holdout_frame(rule: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, int]]:
    lib = load_library(REPO / rule["library"]["path"])
    lib = add_window(lib, rule)
    pre = lib[lib["window"] != "holdout"].reset_index(drop=True)
    wanted = dict(zip(pre["event_id"], pre["home_team_id"], strict=True))
    scores, stats = load_outcomes(wanted, date_cap=rule["split"]["holdout_start"])
    joined = attach_outcomes(pre, scores)
    stats["rows_2027_reaching_outcome_join"] = int((joined["season"] >= lc.LOCK_SEASON_MIN).sum())
    assert stats["rows_2027_reaching_outcome_join"] == 0
    assert not (joined["window"] == "holdout").any()
    return joined, stats


def cmd_plumbing(_a: argparse.Namespace) -> int:
    rule, sha = guard()
    joined, stats = _pre_holdout_frame(rule)
    share, detail = {}, {}
    for seed in PLUMBING_SEEDS:
        sh = shuffle_residuals(joined, seed)
        res = run_screen(rule, sh, full=False)
        tests = [e for e in res["entries"] if e["is_screen_test"]]
        pos = [e["id"] for e in tests if (e["primary"]["ci95"][0] or -1) > 0]
        share[str(seed)] = len(pos) / len(tests)
        detail[str(seed)] = {"n_tests": len(tests), "lb_pos": pos}
        print(f"seed {seed}: {len(pos)}/{len(tests)} plain-95% LB > 0", flush=True)
    verdict = "LEAK_SUSPECT" if max(share.values()) > LEAK_SHARE else "NO_LEAK"
    write_json(
        OUT / "shuffled_plumbing.json",
        {
            "rule_sha256": sha,
            "verdict": verdict,
            "seeds": list(PLUMBING_SEEDS),
            "threshold_share": LEAK_SHARE,
            "share_lb_pos_by_seed": share,
            "detail": detail,
            "outcome_join": stats,
            "definition": "residual targets permuted within game date (rows where the target exists); labels "
            "derived as baseline + permuted residual; full screen pipeline incl. validation selection",
        },
    )
    print(verdict)
    return 3 if verdict == "LEAK_SUSPECT" else 0


def cmd_screen(_a: argparse.Namespace) -> int:
    rule, sha = guard()
    pl = json.loads((OUT / "shuffled_plumbing.json").read_text(encoding="utf-8"))
    if pl.get("rule_sha256") != sha or pl.get("verdict") != "NO_LEAK":
        refuse("shuffled plumbing missing, under another sha, or LEAK_SUSPECT")
    joined, stats = _pre_holdout_frame(rule)
    res = run_screen(rule, joined, full=True)
    res.update(
        {
            "rule_sha256": sha,
            "outcome_join": stats,
            "rows_by_window": joined["window"].value_counts().to_dict(),
        }
    )
    write_json(OUT / "validation_screen.json", res)
    (OUT / "validation_screen.md").write_text(render_screen_md(sha, res), encoding="utf-8", newline="\n")
    print(f"shortlist: {[s['id'] for s in res['shortlist']]}")
    return 0


def cmd_holdout(_a: argparse.Namespace) -> int:
    rule, sha = guard()
    screen_path = OUT / "validation_screen.json"
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    lib = add_window(load_library(REPO / rule["library"]["path"]), rule)
    stats: dict[str, Any] = {}

    def join(df: pd.DataFrame) -> pd.DataFrame:
        use = df[df["window"].isin(["train", "holdout"])].reset_index(drop=True)
        scores, st = load_outcomes(dict(zip(use["event_id"], use["home_team_id"], strict=True)))
        stats.update(st)
        return attach_outcomes(use, scores)

    log_extra = {
        "evaluate_py_sha256": lc.sha256_file(Path(__file__)),
        "validation_screen_sha256": lc.sha256_file(screen_path),
    }
    res = run_holdout(rule, sha, lib, screen, READ_LOG, log_extra, join)
    res["outcome_join"] = stats
    res.setdefault("rows_2027_reaching_outcome_join", 0)
    assert res["rows_2027_reaching_outcome_join"] == 0
    write_json(OUT / "holdout.json", res)
    print(json.dumps(_jsonable(res["verdicts"]), indent=1))
    return 0


DIAGNOSTIC = DATA_MKT / "feature_lab_261127" / "t2" / "leak_diagnostic_atotal_seed1.json"


def plumbing_by_cell(plumbing: dict[str, Any], rule: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per (target, market) cell: tests in the cell and plain-95% LB > 0 counts per seed (from ``detail``)."""
    cells: dict[str, dict[str, Any]] = {}
    for cid in rule["screen_candidates"]:
        cell = ":".join(cid.split(":")[:2])
        cells.setdefault(cell, {"tests": 0, "lb_pos_by_seed": {}})["tests"] += 1
    for seed, d in plumbing["detail"].items():
        for cell in cells:
            cells[cell]["lb_pos_by_seed"][seed] = sum(1 for i in d["lb_pos"] if i.startswith(cell + ":"))
    return cells


def render_stop_card(
    rule: dict[str, Any], sha: str, plumbing: dict[str, Any], diag: dict[str, Any] | None
) -> str:
    """LEAK_SUSPECT stop card: the plan says stop and do not proceed; nothing is scored."""
    cells = plumbing_by_cell(plumbing, rule)
    seeds = sorted(plumbing["detail"])
    L = [
        "# NCAAB feature lab card (quick 261127-2zu, Task 2): STOPPED AT LEAK_SUSPECT",
        "",
        (
            f"Rule `{rule['id']}` sha256 `{sha}`. Research only; no serving change, no promotion. Prices in cents "
            "or percent only."
        ),
        "",
        "## Verdicts",
        "",
        "| target | market | verdict |",
        "|---|---|---|",
    ]
    for t, ms in (("a", rule["shortlist"]["cells"]["a"]), ("b", rule["shortlist"]["cells"]["b"])):
        L += [f"| {t} | {m} | NOT-SCORED (stopped at LEAK_SUSPECT) |" for m in ms]
    L += [
        "",
        (
            "Nothing was tested: these are not NO-GO or NO-IMPROVEMENT verdicts. The validation screen was not run, "
            "no shortlist exists, the locked holdout (from 2025-02-09) was NOT read, and no read_log.jsonl line was "
            "written, so the holdout is still unread under this rule sha."
        ),
        "",
        "## Shuffled plumbing",
        "",
        (
            f"Residual targets (actual minus served, actual minus line) permuted within game date, seeds {seeds}; "
            "full screen pipeline (train-only fits, validation choice of grid and alpha). Stop rule (plan, logged "
            f"before the run): more than {LEAK_SHARE:.0%} of the {plumbing['detail'][seeds[0]]['n_tests']} "
            "candidates with a plain 95% lower bound above 0 for any seed."
        ),
        "",
        "Share per seed: "
        + ", ".join(f"seed {k}: {v:.1%}" for k, v in sorted(plumbing["share_lb_pos_by_seed"].items()))
        + f". Verdict: **{plumbing['verdict']}**.",
        "",
        "| cell | tests | LB > 0 per seed |",
        "|---|---|---|",
    ]
    for cell, d in sorted(cells.items()):
        L.append(f"| {cell} | {d['tests']} | " + ", ".join(str(d["lb_pos_by_seed"][s]) for s in seeds) + " |")
    other = [(d["tests"], sum(d["lb_pos_by_seed"].values())) for c, d in cells.items() if c != "a:total"]
    n_other, pos_other = sum(t for t, _ in other) * len(seeds), sum(p for _, p in other)
    L += [
        "",
        (
            f"Outside a:total: {pos_other} of {n_other} candidate-seeds ({pos_other / n_other:.1%}), near the 2.5% "
            "expected for a one-sided null. a:total: nearly every candidate in every seed. The b:spread "
            "spike in one seed (seed 4: V1, V2, V3, N10, N12) is the correlated rating-minus-line families "
            "(N10 carries a V1 interaction) moving together on one permutation."
        ),
        "",
        "## Diagnosis (POST-HOC, after the stop; no rule change, no re-run of the check)",
        "",
        (
            "The pinned rule fits each target (a) candidate as a ridge with an intercept (the train mean residual) "
            "while the target (a) baseline is the served number with none. Permuting residuals within date keeps "
            "their mean, so a served-number bias survives the shuffle and every a:total candidate (and V10 "
            "calibration) can 'improve' by correcting it. This points to served-total bias, not feature leakage."
        ),
        "",
    ]
    if diag:
        es = diag["entries"]
        ridge = [e for e in es if e.get("excess_over_intercept_only")]
        io = ridge[0]["intercept_only"]["mae"] if ridge else None
        L += [
            (
                f"Seed-1 diagnostic over all {len(es)} a:total candidates (shuffled data): train mean residual "
                f"(actual minus served total) {_f(ridge[0]['intercept_train_mean_residual'], 2)} "
                f"points; the intercept-only reference improves validation MAE by {_ci(io, 3)} points; candidates "
                "whose excess over intercept-only has a plain 95% lower bound above 0: "
                f"{sum(1 for e in ridge if e['excess_over_intercept_only']['ci95'][0] > 0)} of {len(ridge)}."
            ),
            "",
            "| candidate | MAE gain [95% CI] | excess over intercept-only [95% CI] |",
            "|---|---|---|",
        ]
        for e in ridge:
            L.append(f"| {e['id']} | {_ci(e['primary'], 3)} | {_ci(e['excess_over_intercept_only'], 3)} |")
        L.append("")
    L += [
        (
            "Real aggregates now seen (disclosed): the train-window mean residual of served totals (about -1.8 "
            "points: the served total ran high) and of served spreads (about +0.07), and, because the shuffle keeps "
            "each date's residual values, the intercept-only validation MAE gain for totals (so the sign and rough "
            "size of the validation-window served-total bias). No holdout outcome was loaded: plumbing joined "
            f"{plumbing['outcome_join'].get('joined')} train + validation games only; 2026-27 games reaching an outcome "
            f"join: {plumbing['outcome_join'].get('rows_2027_reaching_outcome_join')}."
        ),
        "",
        "## Operator decision needed (resume point)",
        "",
        (
            "1. Amend the rule: target (a) baseline = served number plus the train mean residual (or fit target (a) "
            "candidates without an intercept), re-pin (new sha), rerun plumbing, then screen and the one holdout "
            "read. Such an amendment is a POST-OUTCOME edit for the train and validation windows (their outcomes "
            "were joined under this sha and the amendment is motivated by the bias seen above; the rule's no_go "
            "lists 'a pass on a re-read after any rule edit'). It is clean only for the still-unread holdout; the "
            "operator decides whether a holdout result under the amended rule can count."
        ),
        (
            "Outcome-free context: on the a:total train rows the served total sits on average "
            "+3.03 points above the ESPN closing total (7,449 rows), so the bias is largely a "
            "model-versus-line offset of the v7_served_export total reproduction on its train rows (2022-23 plus "
            "early 2023-24), not a serving finding."
        ),
        (
            "2. Or an explicit go-ahead under the current sha, with a:total marked non-attributable (intercept-driven) "
            "and its verdicts reported only through the excess-over-intercept-only rows."
        ),
        "",
        (
            "Either way the holdout stays PROVISIONAL (it lies inside 2024-25 / 2025-26, which earlier grids read; "
            "confirmation needs the sealed 2026-27 forward check)."
        ),
        "",
        "## Multiplicity and charges (unchanged, for the record)",
        "",
        (
            "- Screen: 97 validation tests; holdout K_h = 15 (one-sided 0.05/15); joint models K 30 spread / 29 total "
            "/ 14 moneyline; prior reads charged: 1m8 (K 9 per market), protocol 261120 (K 21 / 20 / 14)."
        ),
        "",
        "## Caveats",
        "",
        *[f"- {c}" for c in rule["caveats"]],
        "- ESPN play-by-play and predictor were EXCLUDED (pending an operator decision) and not fetched.",
        "",
        "## 2026-27 first-sighting step",
        "",
        "Not run: 2026-27 sealed under protocol 261120, and operator rule: no tests on settled 2026-27 games.",
        "",
    ]
    text = "\n".join(L)
    import re

    if re.search(AMERICAN, text):
        raise AssertionError("card contains a signed three-digit price token")
    return text


def cmd_card(_a: argparse.Namespace) -> int:
    rule, sha = guard()
    load = lambda n: json.loads((OUT / n).read_text(encoding="utf-8"))
    pl = load("shuffled_plumbing.json")
    if pl.get("rule_sha256") != sha:
        refuse("plumbing JSON carries another rule sha")
    if pl.get("verdict") == "LEAK_SUSPECT":
        diag = json.loads(DIAGNOSTIC.read_text(encoding="utf-8")) if DIAGNOSTIC.exists() else None
        (OUT / "feature_lab_card.md").write_text(
            render_stop_card(rule, sha, pl, diag), encoding="utf-8", newline="\n"
        )
        print("stop card written (LEAK_SUSPECT)")
        return 0
    sc, ho = load("validation_screen.json"), load("holdout.json")
    for name, obj in (("plumbing", pl), ("screen", sc), ("holdout", ho)):
        if obj.get("rule_sha256") != sha:
            refuse(f"{name} JSON carries another rule sha")
    (OUT / "feature_lab_card.md").write_text(
        render_card(rule, sha, pl, sc, ho), encoding="utf-8", newline="\n"
    )
    print("card written")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("plumbing", cmd_plumbing),
        ("screen", cmd_screen),
        ("holdout", cmd_holdout),
        ("card", cmd_card),
    ):
        sub.add_parser(name).set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
