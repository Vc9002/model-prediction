"""quick-261127-3kq Task 2, steps 4-5: pinned rule, shuffled plumbing, validation screen, one-shot locked holdout, card.

``rule``        writes rule_feature_lab_261127.json and its canonical sha256 stamp (before any outcome join).
``verify-pin``  recomputes the canonical sha256 and compares it with the stamp (exit 2 on mismatch).
``dryrun``      the whole pipeline on SYNTHETIC outcomes (v7.1 plus noise) into a scratch directory; never joins an
                outcome, never touches the read log. Used before the pin to prove the plumbing and the null pass rate.
``run``         guard (rule sha, committed copy, git ancestry, library sha, prior-season audits) -> outcome join of
                train and validation games -> shuffled plumbing -> validation screen -> shortlist -> ONE logged
                holdout read -> holdout.json and feature_lab_card.md.

Every candidate is v7.1 plus an adjustment fit on train only. Target (a): actual minus v7.1, comparator v7.1 on
identical rows. Target (b): actual minus the ESPN close, comparator line-only (the train-window mean residual).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "baseline_261127"))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc

DATA = nc.LAB_DIR / "feature_lab"
LIBRARY = DATA / "library.parquet"
HOLDOUT_PREDS = DATA / "holdout_predictions.parquet"
OUT = REPO / "outputs" / "ncaaf" / "feature_lab_261127"
LIB_MANIFEST = OUT / "library_manifest.json"
SHUFFLED = OUT / "shuffled_plumbing.json"
SCREEN_JSON = OUT / "validation_screen.json"
SCREEN_MD = OUT / "validation_screen.md"
HOLDOUT_JSON = OUT / "holdout.json"
CARD_MD = OUT / "feature_lab_card.md"
READ_LOG = OUT / "read_log.jsonl"
RULE_PATH = HERE / "rule_feature_lab_261127.json"
RULE_SHA_PATH = HERE / "rule_feature_lab_261127.sha256"
BASELINE_RULE = HERE.parent / "baseline_261127" / "rule_baseline_261127.json"
BASELINE_PARQUET = nc.LAB_DIR / "baseline" / "baseline_predictions.parquet"
BASELINE_CARD = REPO / "outputs" / "ncaaf" / "baseline_261127" / "baseline_card.json"

ALPHAS = (1.0, 10.0, 100.0, 1000.0)
THRESHOLDS = (1.0, 2.0, 3.0, 5.0)
GBM_PARAMS = {
    "max_depth": 3,
    "max_iter": 200,
    "learning_rate": 0.05,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "random_state": 17,
}
K_H = 15
N_BOOT, BOOT_SEED = 4000, 17
SHUFFLE_SEEDS = (101, 102, 103, 104, 105)
LEAK_SHARE = 0.10
MIN_BETS = 100
EARLY_WEEKS = 4

CELLS: dict[str, tuple[str, ...]] = {
    "a_spread": ("V1", "V2", "V3", "V4", "V5", "V6", *(f"N{i}" for i in range(1, 13)), "J1", "J2"),
    "a_total": ("V1", "V2", "V4", "V6", "V7", *(f"N{i}" for i in range(1, 10)), "N12", "J1", "J2"),
    "a_moneyline": ("V5", "V6", "J1"),
    "b_spread": ("V1", "V2", "V3", "V4", "V5", *(f"N{i}" for i in range(1, 13)), "J1", "J2"),
    "b_total": ("V1", "V2", "V4", "V7", *(f"N{i}" for i in range(1, 10)), "N12", "J1", "J2"),
}
VARIANTS: dict[
    str, tuple[str, ...]
] = {  # grid members of the ladder families (columns tagged <family>__<tag>__)
    "V1": ("hl15", "hl30", "hl90"),
    "V2": ("cap21", "cap28", "cap35", "ng"),
    "V3": ("k10", "k25"),
}
CALIBRATORS = ("isotonic", "beta")
CARRY_OVER = (
    "No v7.1 number in the train or validation windows is out-of-sample: the train window lies inside v7.1's own "
    "stage-2 fit window (to 2022-11-11), and the validation window is fit sample up to that date and v7.1's grid "
    "selection sample after it. Both favour the v7.1 comparator."
)


def _b():
    import baseline as b

    return b


# ================================================================================================ data
def kind_of(cell: str) -> str:
    return "s" if cell.endswith(("spread", "moneyline")) else "t"


def group_columns(columns: Sequence[str], group: str, kind: str, variant: str | None = None) -> list[str]:
    """A group's columns for a cell kind: ``__s``/``__t`` match the kind, team-level ``__x`` serve both."""
    out = []
    for c in columns:
        parts = c.split("__")
        if len(parts) != 3 or parts[0] != group or parts[2] not in (kind, "x"):
            continue
        if variant is not None and parts[1] != variant:
            continue
        out.append(c)
    return out


def joint_columns(columns: Sequence[str], cell: str, dropped: Sequence[str]) -> list[str]:
    groups = [g for g in CELLS[cell] if g not in ("V6", "J1", "J2") and g not in dropped]
    return [c for g in groups for c in group_columns(columns, g, kind_of(cell))]


@dataclass
class Frame:
    """Aligned arrays over the library cohort (one row per game)."""

    event_id: np.ndarray
    date: np.ndarray
    season: np.ndarray
    window: np.ndarray
    week: np.ndarray
    is_fcs: np.ndarray
    post: np.ndarray
    x: Any  # pandas DataFrame of library features
    base: Any  # pandas DataFrame of baseline predictions (v7.1, v5.2, close)
    margin: np.ndarray = field(default_factory=lambda: np.zeros(0))
    total: np.ndarray = field(default_factory=lambda: np.zeros(0))


def load_frame() -> Frame:
    import pandas as pd

    lib = pd.read_parquet(LIBRARY)
    base = pd.read_parquet(BASELINE_PARQUET)
    _b().assert_outcome_free(base.columns)
    keep = [
        "event_id",
        "v71_mu",
        "v71_tot",
        "v71_p_home_win",
        "v71_p_home_cover",
        "v71_p_over",
        "v71_margin_sd",
        "v71_total_sd",
        "close_home_margin",
        "close_total",
        "v5_mu",
        "v5_tot",
    ]
    df = lib.merge(base[keep], on="event_id", how="left")
    feats = [c for c in lib.columns if "__" in c]
    return Frame(
        event_id=df["event_id"].astype(str).to_numpy(),
        date=df["eastern_date"].astype(str).to_numpy(),
        season=df["season"].to_numpy(int),
        window=df["window"].astype(str).to_numpy(),
        week=df["week"].to_numpy(int),
        is_fcs=df["N9__fcs_game__x"].to_numpy(float) > 0.5,
        post=df["postseason"].to_numpy(bool),
        x=df[feats].reset_index(drop=True),
        base=df[keep].reset_index(drop=True),
    )


# ================================================================================================ preprocessing
class Prep:
    """Train-only imputation means, z-scaling and missing indicators (indicators for columns with a NaN in train)."""

    def fit(self, x: np.ndarray) -> Prep:
        self.mean = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
        self.mean = np.where(np.isfinite(self.mean), self.mean, 0.0)
        filled = np.where(np.isfinite(x), x, self.mean)
        self.sd = filled.std(axis=0)
        self.sd = np.where(self.sd > 1e-12, self.sd, 1.0)
        self.ind = np.where((~np.isfinite(x)).any(axis=0))[0]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        miss = ~np.isfinite(x)
        z = (np.where(miss, self.mean, x) - self.mean) / self.sd
        return np.column_stack([z, miss[:, self.ind].astype(float)]) if len(self.ind) else z


def ridge_fit(z: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    zm, ym = z.mean(axis=0), y.mean()
    zc = z - zm
    beta = np.linalg.solve(zc.T @ zc + alpha * np.eye(z.shape[1]), zc.T @ (y - ym))
    return beta, float(ym - zm @ beta)


@dataclass
class Fitted:
    kind: str  # ridge | gbm | intercept
    prep: Prep | None
    beta: np.ndarray | None = None
    icpt: float = 0.0
    model: Any = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "intercept":
            return np.full(len(x), self.icpt)
        z = self.prep.transform(x)  # type: ignore[union-attr]
        if self.kind == "gbm":
            return self.model.predict(z)
        return z @ self.beta + self.icpt  # type: ignore[operator]


def fit_model(x: np.ndarray, y: np.ndarray, kind: str, alpha: float) -> Fitted:
    prep = Prep().fit(x)
    z = prep.transform(x)
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor

        m = HistGradientBoostingRegressor(**GBM_PARAMS).fit(z, y)
        return Fitted("gbm", prep, model=m)
    beta, icpt = ridge_fit(z, y, alpha)
    return Fitted("ridge", prep, beta=beta, icpt=icpt)


# ================================================================================================ calibrators (V6)
def fit_calibrator(p: np.ndarray, y: np.ndarray, method: str) -> Any:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(q, y)
        return lambda s: iso.predict(np.clip(s, 1e-6, 1 - 1e-6))
    from sklearn.linear_model import LogisticRegression

    feats = np.column_stack([np.log(q), -np.log(1 - q)])
    lr = LogisticRegression(C=1e6, max_iter=500).fit(feats, y)

    def beta(s: np.ndarray) -> np.ndarray:
        s = np.clip(s, 1e-6, 1 - 1e-6)
        return lr.predict_proba(np.column_stack([np.log(s), -np.log(1 - s)]))[:, 1]

    return beta


# ================================================================================================ scoring helpers
def shift_prob(p: np.ndarray, adj: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """v7.1's probability moved by a mean shift: Phi(Phi^-1(p) + adj / sd) (normal shift of v7.1's own pmf)."""
    from scipy.stats import norm

    q = np.clip(p, 1e-9, 1 - 1e-9)
    return norm.cdf(norm.ppf(q) + adj / np.maximum(sd, 1e-6))


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (p - y) ** 2


def logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


class Boot:
    """Date-clustered bootstrap (Task 1's weights: 4000 resamples, seed 17) of a per-row improvement's mean."""

    def __init__(self, dates: np.ndarray) -> None:
        self.inv, self.w = _b().boot_weights(dates, N_BOOT, BOOT_SEED)
        self.d = self.w.shape[1]

    def dist(self, values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        m = np.ones(len(values), bool) if mask is None else mask
        v = np.where(m, values, 0.0)
        s = self.w @ np.bincount(self.inv, weights=v, minlength=self.d)
        n = self.w @ np.bincount(self.inv, weights=m.astype(float), minlength=self.d)
        return s / np.maximum(n, 1)


def summarise(values: np.ndarray, boot: Boot, mask: np.ndarray | None = None, alpha_one_sided: float = 0.025):
    m = np.ones(len(values), bool) if mask is None else mask
    dist = boot.dist(values, m)
    est = float(values[m].mean()) if m.any() else math.nan
    p = float((1 + np.sum(dist <= 0)) / (len(dist) + 1))
    return {
        "n": int(m.sum()),
        "estimate": est,
        "ci95": [float(np.quantile(dist, 0.025)), float(np.quantile(dist, 0.975))],
        "lower_bound": float(np.quantile(dist, alpha_one_sided)),
        "alpha_one_sided": alpha_one_sided,
        "p_one_sided": p,
    }


def holm(pvals: Sequence[float], m: int | None = None) -> list[float]:
    """Holm step-down adjusted p-values over a family of size ``m`` (default: the number of p-values)."""
    k = len(pvals)
    mm = k if m is None else m
    order = np.argsort(pvals)
    adj = np.zeros(k)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (mm - rank) * pvals[i]))
        adj[i] = run
    return adj.tolist()


# ================================================================================================ candidates
@dataclass
class Cand:
    cell: str
    name: str
    configs: list[dict[str, Any]]  # each: {"cols", "model", "alpha", "variant"/"calibrator"}
    restrict_seasons: list[int] | None = None


def build_candidates(columns: Sequence[str], coverage: Mapping[str, Any]) -> list[Cand]:
    dropped = [g for g, d in coverage.items() if d.get("decision") == "DROPPED"]
    out = []
    for cell, groups in CELLS.items():
        kind = kind_of(cell)
        for g in groups:
            if g in dropped:
                continue
            restrict = None
            d = coverage.get(g, {})
            if d.get("decision") == "RESTRICT_TO_PASSING_SEASONS":
                restrict = sorted(int(s) for s, v in d["train_season_coverage"].items() if v >= 0.90)
            cfgs: list[dict[str, Any]] = []
            if g == "V6":
                cfgs = [{"calibrator": c} for c in CALIBRATORS]
            elif g in ("J1", "J2"):
                cols = joint_columns(columns, "a_spread" if cell == "a_moneyline" else cell, dropped)
                if g == "J1":
                    cfgs = [{"cols": cols, "model": "ridge", "alpha": a} for a in ALPHAS]
                else:
                    cfgs = [{"cols": cols, "model": "gbm", "alpha": 0.0}]
            elif g in VARIANTS:
                for v in VARIANTS[g]:
                    cols = group_columns(columns, g, kind, v)
                    if cols:
                        cfgs += [{"cols": cols, "model": "ridge", "alpha": a, "variant": v} for a in ALPHAS]
            else:
                cols = group_columns(columns, g, kind)
                if cols:
                    cfgs = [{"cols": cols, "model": "ridge", "alpha": a} for a in ALPHAS]
            if cfgs:
                out.append(Cand(cell, g, cfgs, restrict))
    return out


@dataclass
class Data:
    """Per-cell arrays; ``y_a`` (actual) is supplied by the caller: the real join or a synthetic draw."""

    fr: Frame
    margin: np.ndarray
    total: np.ndarray

    def xmat(self, cols: Sequence[str], perm: np.ndarray | None = None) -> np.ndarray:
        x = self.fr.x[list(cols)].to_numpy(float)
        return x if perm is None else x[perm]

    def col(self, name: str) -> np.ndarray:
        return self.fr.base[name].to_numpy(float)


def target_a(d: Data, cell: str) -> tuple[np.ndarray, np.ndarray]:
    """(actual, v7.1 prediction) for an (a) cell (moneyline uses the margin)."""
    if cell == "a_total":
        return d.total, d.col("v71_tot")
    return d.margin, d.col("v71_mu")


def target_b(d: Data, cell: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(actual minus close, close, v7.1 minus close)."""
    if cell == "b_total":
        close = d.col("close_total")
        return d.total - close, close, d.col("v71_tot") - close
    close = d.col("close_home_margin")
    return d.margin - close, close, d.col("v71_mu") - close


def primary_improvement(
    d: Data, cell: str, name: str, adj: np.ndarray, pcal: np.ndarray | None
) -> np.ndarray:
    """Per-row improvement (comparator loss minus candidate loss) of the candidate's primary metric; NaN rows are
    outside the metric (no close, a push)."""
    if cell == "a_moneyline":
        y = (d.margin > 0).astype(float)
        p0 = d.col("v71_p_home_win")
        p1 = pcal if pcal is not None else shift_prob(p0, adj, d.col("v71_margin_sd"))
        return logloss(p0, y) - logloss(p1, y)
    if name == "V6":
        if cell == "a_spread":
            res = d.margin - d.col("close_home_margin")
            p0 = d.col("v71_p_home_cover")
        else:
            res = d.total - d.col("close_total")
            p0 = d.col("v71_p_over")
        y = (res > 0).astype(float)
        ok = np.isfinite(res) & (res != 0) & np.isfinite(p0)
        imp = brier(p0, y) - brier(np.asarray(pcal), y)
        return np.where(ok, imp, np.nan)
    actual, base = target_a(d, cell)
    return np.abs(actual - base) - np.abs(actual - (base + adj))


def v6_outcome(d: Data, cell: str) -> tuple[np.ndarray, np.ndarray]:
    """(binary outcome, rows in the metric) for V6's cell."""
    if cell == "a_moneyline":
        y = (d.margin > 0).astype(float)
        return y, np.isfinite(d.margin)
    res = d.margin - d.col("close_home_margin") if cell == "a_spread" else d.total - d.col("close_total")
    return (res > 0).astype(float), np.isfinite(res) & (res != 0)


def v6_vs_base_rate(d: Data, cell: str, pc: np.ndarray) -> np.ndarray:
    """Shuffle statistic for V6: improvement over a constant train base rate (the shuffled null's centre)."""
    y, ok = v6_outcome(d, cell)
    tr = ok & (d.fr.window == "train")
    base = np.full(len(y), float(y[tr].mean()))
    loss = logloss if cell == "a_moneyline" else brier
    return np.where(ok & np.isfinite(pc), loss(base, y) - loss(np.nan_to_num(pc, nan=0.5), y), np.nan)


@dataclass
class Fit:
    cand: Cand
    config: dict[str, Any]
    model: Any  # Fitted or calibrator
    threshold: float | None = None


def masks(fr: Frame) -> dict[str, np.ndarray]:
    return {w: fr.window == w for w in ("train", "validation", "holdout")}


def fit_rows(d: Data, cand: Cand, valid: np.ndarray) -> np.ndarray:
    m = (d.fr.window == "train") & valid
    if cand.restrict_seasons is not None:
        m &= np.isin(d.fr.season, cand.restrict_seasons)
    return m


def fit_config(d: Data, cand: Cand, cfg: Mapping[str, Any], perm: np.ndarray | None, ref_only: bool = False):
    """Fit one configuration on train; return (model, adj over all rows, calibrated prob or None)."""
    cell = cand.cell
    if cand.name == "V6":
        if cell == "a_moneyline":
            p0, y = d.col("v71_p_home_win"), (d.margin > 0).astype(float)
            ok = np.isfinite(p0)
        elif cell == "a_spread":
            res = d.margin - d.col("close_home_margin")
            p0, y = d.col("v71_p_home_cover"), (res > 0).astype(float)
            ok = np.isfinite(res) & (res != 0) & np.isfinite(p0)
        else:
            res = d.total - d.col("close_total")
            p0, y = d.col("v71_p_over"), (res > 0).astype(float)
            ok = np.isfinite(res) & (res != 0) & np.isfinite(p0)
        pin = p0 if perm is None else p0[perm]
        tr = fit_rows(d, cand, ok & np.isfinite(pin))
        cal = fit_calibrator(pin[tr], y[tr], cfg["calibrator"])
        pc = np.where(np.isfinite(pin), cal(np.nan_to_num(pin, nan=0.5)), np.nan)
        return cal, np.zeros(len(p0)), pc
    if cell.startswith("b_"):
        yb, _, gap = target_b(d, cell)
        x = np.column_stack([gap, d.xmat(cfg["cols"], perm)]) if not ref_only else gap[:, None]
        ok = np.isfinite(yb) & np.isfinite(gap)
        tr = fit_rows(d, cand, ok)
        m = fit_model(x[tr], yb[tr], cfg["model"], cfg["alpha"])
        return m, np.where(ok, m.predict(x), np.nan), None
    src = "a_spread" if cell == "a_moneyline" else cell
    actual, base = target_a(d, src)
    x = d.xmat(cfg["cols"], perm)
    ok = np.isfinite(actual) & np.isfinite(base)
    tr = fit_rows(d, cand, ok)
    m = fit_model(x[tr], (actual - base)[tr], cfg["model"], cfg["alpha"])
    return m, m.predict(x), None


def line_only(d: Data, cell: str) -> np.ndarray:
    yb, _, _ = target_b(d, cell)
    tr = (d.fr.window == "train") & np.isfinite(yb)
    return np.full(len(yb), float(yb[tr].mean()))


def b_improvement(d: Data, cell: str, pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    yb, _, _ = target_b(d, cell)
    return (yb - ref) ** 2 - (yb - pred) ** 2


def bet_returns(d: Data, cell: str, pred: np.ndarray, thr: float, price: float, fee: bool = True):
    """Per-row return of the side bet at |pred| >= thr (NaN = no bet or push)."""
    yb, _, _ = target_b(d, cell)
    bet = np.isfinite(pred) & (np.abs(pred) >= thr) & np.isfinite(yb) & (yb != 0)
    won = np.where(pred > 0, yb > 0, yb < 0)
    cost = price + (nc.taker_fee(price) if fee else 0.0)
    return np.where(bet, np.where(won, 1.0 / cost - 1.0, -1.0), np.nan)


VERDICT_PRICE = 0.5 + nc.VERDICT_PREMIUM  # 51 cents; bet_returns adds the taker fee (52.75 cents all-in)


def choose(d: Data, cand: Cand, win: np.ndarray, perm: np.ndarray | None, ref_b: dict[str, np.ndarray]):
    """Fit every config on train, choose on validation (point improvement of the primary metric; for (b) the MSE
    delta, then the threshold by fee-netted ROI among thresholds with >= 100 validation bets)."""
    best = None
    for cfg in cand.configs:
        model, adj, pc = fit_config(d, cand, cfg, perm)
        if cand.cell.startswith("b_"):
            # shuffle: the gap-only reference fit with the SAME model and alpha, so shrinkage alone cannot pass
            ref = ref_b["line"] if perm is None else fit_config(d, cand, cfg, None, ref_only=True)[1]
            imp = b_improvement(d, cand.cell, adj, ref)
        elif cand.name == "V6" and perm is not None:
            imp = v6_vs_base_rate(
                d, cand.cell, np.asarray(pc)
            )  # a permuted calibrator returns ~the base rate
        else:
            imp = primary_improvement(d, cand.cell, cand.name, adj, pc)
        m = win & np.isfinite(imp)
        score = float(imp[m].mean()) if m.any() else -math.inf
        if best is None or score > best[0]:
            best = (score, cfg, model, adj, pc, imp)
    assert best is not None
    _, cfg, model, adj, pc, imp = best
    thr = None
    if cand.cell.startswith("b_"):
        cands = []
        for t in THRESHOLDS:
            r = bet_returns(d, cand.cell, adj, t, VERDICT_PRICE)
            mm = win & np.isfinite(r)
            if mm.sum() >= MIN_BETS:
                cands.append((float(r[mm].mean()), t))
        thr = max(cands)[1] if cands else THRESHOLDS[0]
    return Fit(cand, cfg, model, thr), adj, pc, imp


# ================================================================================================ screen
def screen(d: Data, cands: Sequence[Cand], perm: np.ndarray | None = None) -> list[dict[str, Any]]:
    w = masks(d.fr)
    val = w["validation"]
    boot = Boot(d.fr.date[val])
    ref_b = {}
    for cell in ("b_spread", "b_total"):
        ref_b[f"line_{cell}"] = line_only(d, cell)
        gap_c = Cand(cell, "V0", [{"cols": [], "model": "ridge", "alpha": 1.0}])
        ref_b[f"gap_{cell}"] = fit_config(d, gap_c, gap_c.configs[0], None, ref_only=True)[1]
    out = []
    for c in cands:
        rb = {"line": ref_b.get(f"line_{c.cell}"), "gap": ref_b.get(f"gap_{c.cell}")}
        fit, adj, pc, imp = choose(d, c, val, perm, rb)
        imp_v = imp[val]
        mask = np.isfinite(imp_v)
        s = summarise(np.nan_to_num(imp_v), boot, mask)
        rec = {"cell": c.cell, "candidate": c.name, "chosen": _cfg_label(fit.config), "primary": s}
        if fit.threshold is not None:
            rec["threshold"] = fit.threshold
        if perm is None:
            rec["detail"] = detail(d, c, fit, adj, pc, val, boot)
        out.append(rec)
    if perm is None:
        ps = [r["primary"]["p_one_sided"] for r in out]
        for r, h in zip(out, holm(ps), strict=True):
            r["primary"]["holm_p_screen"] = h
    return out


def _cfg_label(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k != "cols"} | (
        {"n_cols": len(cfg["cols"])} if "cols" in cfg else {}
    )


def subgroup_masks(fr: Frame, rows: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "weeks_0_4": rows & (fr.week <= EARLY_WEEKS) & ~fr.post,
        "fbs_vs_fbs": rows & ~fr.is_fcs,
        "fcs_involved": rows & fr.is_fcs,
        "postseason": rows & fr.post,
    }


def detail(d: Data, c: Cand, fit: Fit, adj: np.ndarray, pc: np.ndarray | None, rows: np.ndarray, boot_: Boot):
    """Secondary metrics on ``rows`` (descriptive): (a) MAE/RMSE/prob deltas vs v7.1 and v5.2; (b) MSE delta, slope,
    side record, ROI grid. Per-season splits and pre-registered subgroups of the primary improvement."""
    out: dict[str, Any] = {}
    cell = c.cell
    if cell.startswith("a_") and c.name != "V6":
        src = "a_spread" if cell == "a_moneyline" else cell
        actual, base = target_a(d, src)
        cand = base + adj
        v5 = d.col("v5_tot") if src == "a_total" else d.col("v5_mu")
        ok = rows & np.isfinite(actual)
        out["mae_v71"] = float(np.abs(actual - base)[ok].mean())
        out["mae_candidate"] = float(np.abs(actual - cand)[ok].mean())
        out["rmse_delta"] = float(
            math.sqrt(((actual - base) ** 2)[ok].mean()) - math.sqrt(((actual - cand) ** 2)[ok].mean())
        )
        ok5 = ok & np.isfinite(v5)
        out["mae_improvement_vs_v52_descriptive"] = float(
            (np.abs(actual - v5) - np.abs(actual - cand))[ok5].mean()
        )
        if src == "a_spread":
            res = d.margin - d.col("close_home_margin")
            y = (res > 0).astype(float)
            okc = rows & np.isfinite(res) & (res != 0) & np.isfinite(d.col("v71_p_home_cover"))
            p0 = d.col("v71_p_home_cover")
            p1 = shift_prob(p0, adj, d.col("v71_margin_sd"))
            out["cover_brier_delta"] = float((brier(p0, y) - brier(p1, y))[okc].mean())
            out["cover_logloss_delta"] = float((logloss(p0, y) - logloss(p1, y))[okc].mean())
            yw = (d.margin > 0).astype(float)
            pw0 = d.col("v71_p_home_win")
            pw1 = shift_prob(pw0, adj, d.col("v71_margin_sd"))
            out["ml_brier_delta"] = float((brier(pw0, yw) - brier(pw1, yw))[ok].mean())
            out["ml_logloss_delta"] = float((logloss(pw0, yw) - logloss(pw1, yw))[ok].mean())
        else:
            res = d.total - d.col("close_total")
            y = (res > 0).astype(float)
            okc = rows & np.isfinite(res) & (res != 0) & np.isfinite(d.col("v71_p_over"))
            p0 = d.col("v71_p_over")
            p1 = shift_prob(p0, adj, d.col("v71_total_sd"))
            out["over_brier_delta"] = float((brier(p0, y) - brier(p1, y))[okc].mean())
            out["over_logloss_delta"] = float((logloss(p0, y) - logloss(p1, y))[okc].mean())
        imp = primary_improvement(d, cell, c.name, adj, pc)
    elif c.name == "V6":
        imp = primary_improvement(d, cell, c.name, adj, pc)
        if cell == "a_moneyline":
            yw = (d.margin > 0).astype(float)
            pw0 = d.col("v71_p_home_win")
            ok = rows & np.isfinite(pw0)
            out["ml_brier_delta"] = float((brier(pw0, yw) - brier(np.asarray(pc), yw))[ok].mean())
    else:
        yb, close, _ = target_b(d, cell)
        ok = rows & np.isfinite(yb) & np.isfinite(adj)
        line = line_only(d, cell)
        gapc = Cand(cell, "V0", [{"cols": [], "model": "ridge", "alpha": 1.0}])
        gap_pred = fit_config(d, gapc, gapc.configs[0], None, ref_only=True)[1]
        out["mse_delta_vs_line"] = float(b_improvement(d, cell, adj, line)[ok].mean())
        out["mse_delta_vs_gap_only"] = float(b_improvement(d, cell, adj, gap_pred)[ok].mean())
        actual = d.total if cell == "b_total" else d.margin
        out["ortho_slope"] = _b().ortho_slope(actual[ok], close[ok], close[ok] + adj[ok], d.fr.date[ok])
        resid_sd = float(np.nanstd((yb - adj)[(d.fr.window == "train") & np.isfinite(yb)]))
        from scipy.stats import norm

        yc = (yb > 0).astype(float)
        okc = ok & (yb != 0)
        p1 = norm.cdf(adj / resid_sd)
        p0 = norm.cdf(line / resid_sd)
        out["cover_brier_at_line_delta"] = float((brier(p0, yc) - brier(p1, yc))[okc].mean())
        out["side_record"] = _b().side_record(
            actual[ok], close[ok], close[ok] + adj[ok], d.fr.date[ok], float(fit.threshold or THRESHOLDS[0])
        )
        imp = b_improvement(d, cell, adj, line)
    per = {}
    for s in sorted(set(d.fr.season[rows].tolist())):
        m = rows & (d.fr.season == s) & np.isfinite(imp)
        per[int(s)] = {"n": int(m.sum()), "improvement": float(imp[m].mean()) if m.any() else None}
    out["per_season"] = per
    out["subgroups_descriptive"] = {
        k: {"n": int((m & np.isfinite(imp)).sum()), "improvement": _mean(imp, m)}
        for k, m in subgroup_masks(d.fr, rows).items()
    }
    return out


def _mean(v: np.ndarray, m: np.ndarray) -> float | None:
    mm = m & np.isfinite(v)
    return float(v[mm].mean()) if mm.any() else None


def shortlist(screen_rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """At most 3 per cell: rank by validation point improvement among candidates whose plain 95% lower bound is > 0."""
    out: dict[str, list[str]] = {c: [] for c in CELLS}
    for cell in CELLS:
        ok = [r for r in screen_rows if r["cell"] == cell and r["primary"]["ci95"][0] > 0]
        ok.sort(key=lambda r: -r["primary"]["estimate"])
        out[cell] = [r["candidate"] for r in ok[:3]]
    return out


# ================================================================================================ shuffle
def within_date_perm(dates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = np.arange(len(dates))
    for dte in np.unique(dates):
        idx = np.where(dates == dte)[0]
        perm[idx] = rng.permutation(idx)
    return perm


def shuffled_plumbing(d: Data, cands: Sequence[Cand]) -> dict[str, Any]:
    runs = []
    for seed in SHUFFLE_SEEDS:
        perm = within_date_perm(d.fr.date, seed)
        rows = screen(d, cands, perm)
        passing = [f"{r['cell']}:{r['candidate']}" for r in rows if r["primary"]["ci95"][0] > 0]
        runs.append(
            {"seed": seed, "n_candidates": len(rows), "n_lb_above_0": len(passing), "passing": passing}
        )
    worst = max(r["n_lb_above_0"] / max(1, r["n_candidates"]) for r in runs)
    return {
        "definition": "candidate feature block permuted within date (outcome, v7.1 and close stay tied per row); V6 "
        "permutes v7.1's probability within date and is scored against a constant train base rate; (b) is scored "
        "against a gap-only reference fit with the same model and alpha",
        "runs": runs,
        "worst_share": worst,
        "leak_threshold_share": LEAK_SHARE,
        "leak_suspect": worst > LEAK_SHARE,
    }


# ================================================================================================ holdout
def holdout_scores(d: Data, cands: Sequence[Cand], short: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    w = masks(d.fr)
    ho, val = w["holdout"], w["validation"]
    boot = Boot(d.fr.date[ho])
    alpha = 0.05 / K_H
    ref_b = {}
    for cell in ("b_spread", "b_total"):
        ref_b[f"line_{cell}"] = line_only(d, cell)
        gap_c = Cand(cell, "V0", [{"cols": [], "model": "ridge", "alpha": 1.0}])
        ref_b[f"gap_{cell}"] = fit_config(d, gap_c, gap_c.configs[0], None, ref_only=True)[1]
    results: list[dict[str, Any]] = []
    preds: dict[str, np.ndarray] = {}
    for c in cands:
        if c.name not in short.get(c.cell, []):
            continue
        rb = {"line": ref_b.get(f"line_{c.cell}"), "gap": ref_b.get(f"gap_{c.cell}")}
        fit, adj, pc, _ = choose(d, c, val, None, rb)  # selection on validation only; holdout untouched here
        if c.cell.startswith("b_"):
            imp = b_improvement(d, c.cell, adj, rb["line"])
        else:
            imp = primary_improvement(d, c.cell, c.name, adj, pc)
        iv = imp[ho]
        prim = summarise(np.nan_to_num(iv), boot, np.isfinite(iv), alpha_one_sided=alpha)
        rec: dict[str, Any] = {
            "cell": c.cell,
            "candidate": c.name,
            "chosen": _cfg_label(fit.config),
            "primary": prim,
        }
        if c.cell.startswith("b_"):
            ret = bet_returns(d, c.cell, adj, float(fit.threshold), VERDICT_PRICE)[ho]
            mret = np.isfinite(ret)
            roi = summarise(np.nan_to_num(ret), boot, mret, alpha_one_sided=alpha)
            rec["threshold"] = fit.threshold
            rec["roi_net_verdict"] = roi
            rec["n_bets"] = int(mret.sum())
            rec["roi_grid_pct"] = {
                f"{round(100 * (0.5 + pr))}c_net": _pct(
                    bet_returns(d, c.cell, adj, float(fit.threshold), 0.5 + pr)[ho]
                )
                for pr in nc.PRICE_GRID
            }
            rec["roi_gross_51c_pct"] = _pct(
                bet_returns(d, c.cell, adj, float(fit.threshold), 0.51, fee=False)[ho]
            )
            rec["maker_reference_49c_pct_fill_not_assured"] = _pct(
                bet_returns(d, c.cell, adj, float(fit.threshold), 0.49, fee=False)[ho]
            )
            rec["mse_delta_vs_gap_only"] = _mean(b_improvement(d, c.cell, adj, rb["gap"]), ho)
        rec["detail"] = detail(d, c, fit, adj, pc, ho, boot)
        if c.name in ("J1", "J2") and c.cell != "a_moneyline":
            rec["ablation_drop_one_group"] = ablations(d, c, fit, ho)
        results.append(rec)
        preds[f"{c.cell}:{c.name}"] = adj if pc is None else pc
    hp = holm([r["primary"]["p_one_sided"] for r in results], m=K_H) if results else []
    for r, h in zip(results, hp, strict=True):
        r["primary"]["holm_p_kh15"] = h
        r["verdict"] = verdict(r)
    refs = holdout_references(d, ho)
    return {"results": results, "references": refs, "preds": preds}


def _pct(r: np.ndarray) -> float | None:
    m = np.isfinite(r)
    return round(100 * float(r[m].mean()), 2) if m.any() else None


def verdict(r: Mapping[str, Any]) -> str:
    """The rule's NO-GO conditions, verbatim in effect: (a) needs the K_h-adjusted lower bound of the primary
    improvement above 0; (b) needs BOTH the fee-netted ROI and the MSE-delta K_h-adjusted bounds above 0 with at
    least 100 holdout bets (fewer is INSUFFICIENT-N)."""
    if r["cell"].startswith("a_"):
        return "IMPROVES-MODEL-PROVISIONAL" if r["primary"]["lower_bound"] > 0 else "NO-IMPROVEMENT"
    if r["n_bets"] < MIN_BETS:
        return "INSUFFICIENT-N"
    if r["primary"]["lower_bound"] > 0 and r["roi_net_verdict"]["lower_bound"] > 0:
        return "GO-PROVISIONAL"
    return "NO-GO"


def ablations(d: Data, c: Cand, fit: Fit, ho: np.ndarray) -> dict[str, Any]:
    """Drop-one-group refits of a shortlisted joint model with its chosen settings (descriptive)."""
    out = {}
    cols = list(fit.config["cols"])
    groups = sorted({x.split("__")[0] for x in cols})
    full = None
    for g in [None, *groups]:
        keep = [x for x in cols if g is None or x.split("__")[0] != g]
        cfg = {**fit.config, "cols": keep}
        _, adj, pc = fit_config(d, c, cfg, None)
        if c.cell.startswith("b_"):
            imp = b_improvement(d, c.cell, adj, line_only(d, c.cell))
        else:
            imp = primary_improvement(d, c.cell, c.name, adj, pc)
        v = _mean(imp, ho)
        if g is None:
            full = v
        else:
            out[g] = {
                "improvement_without": v,
                "loss_from_dropping": None if v is None or full is None else full - v,
            }
    return {"full": full, "drop_one": out}


def holdout_references(d: Data, ho: np.ndarray) -> dict[str, Any]:
    out = {}
    for name, actual, cols in (
        ("margin", d.margin, ("v71_mu", "v5_mu", "close_home_margin")),
        ("total", d.total, ("v71_tot", "v5_tot", "close_total")),
    ):
        r = {}
        common = ho & np.isfinite(actual)
        for c in cols:
            common &= np.isfinite(d.col(c))
        for c in cols:
            r[c] = float(np.abs(actual - d.col(c))[common].mean())
        r["n_common"] = int(common.sum())
        out[f"{name}_mae"] = r
    return out


# ================================================================================================ rule
def rule_payload() -> dict[str, Any]:
    man = json.loads(LIB_MANIFEST.read_text(encoding="utf-8"))
    base_rule = json.loads(BASELINE_RULE.read_text(encoding="utf-8"))
    cov = man["coverage_decisions"]
    cands = build_candidates(man["features"], cov)
    k_screen = len(cands)
    return {
        "id": "ncaaf-feature-lab-rule-1",
        "prior_season_rule": nc.PRIOR_SEASON_RULE,
        "cohort": "Task 1 prior-season cohort: v5 replay rows 2016-2025 with a v7.1 call (no-calls never scored); "
        "the library row set",
        "split": base_rule["split"],
        "baseline_rule_sha256": nc.canonical_sha256(base_rule),
        "library_sha256": man["library_sha256"],
        "library_manifest_sha256": nc.file_sha256(LIB_MANIFEST),
        "targets": {
            "a": "actual minus v7.1 (margin or total); verdict comparator v7.1 on identical rows; deltas vs served "
            "v5.2 descriptive (no extra K)",
            "b": "actual minus the ESPN close; comparator line-only (train-window mean residual); every candidate "
            "includes the v7.1-minus-close gap as a feature; a gap-only reference is reported descriptively",
        },
        "cells": {c: list(g) for c, g in CELLS.items()},
        "candidates": [
            {
                "cell": c.cell,
                "candidate": c.name,
                "configs": [_cfg_label(x) | ({"cols": x["cols"]} if "cols" in x else {}) for x in c.configs],
                "restrict_train_seasons": c.restrict_seasons,
            }
            for c in cands
        ],
        "variants": {k: list(v) for k, v in VARIANTS.items()} | {"V6": list(CALIBRATORS)},
        "estimators": {
            "ridge_alpha_grid": list(ALPHAS),
            "ridge_note": "on train-only z-scored features plus missing indicators; intercept fit; alpha chosen on "
            "validation",
            "gbm": GBM_PARAMS | {"model": "HistGradientBoostingRegressor", "loss": "squared_error"},
            "v6": "isotonic or beta (logistic on log p, -log(1-p)) calibration of v7.1's cover/over/ML probability, "
            "fit on train",
            "preprocessing": "train-only imputation means and z-scale; missing indicators for columns with a NaN in "
            "train",
            "probability_shift": "a mean adjustment moves v7.1's probability as Phi(Phi^-1(p) + adj / sd_v71)",
        },
        "primary_metric": {
            "a_spread": "margin MAE improvement over v7.1 (V6: cover Brier at the close, pushes excluded)",
            "a_total": "total MAE improvement over v7.1 (V6: over Brier at the close, pushes excluded)",
            "a_moneyline": "ML log-loss improvement over v7.1",
            "b_spread": "MSE improvement over line-only",
            "b_total": "MSE improvement over line-only",
        },
        "selection": "each candidate's grid (variant/calibrator x alpha) chosen on validation by point improvement of "
        "the primary metric; (b) threshold in {1,2,3,5} points chosen on validation by fee-netted ROI at the verdict "
        "price among thresholds with >= 100 validation bets (else 1)",
        "bet_threshold_grid_points": list(THRESHOLDS),
        "shortlist_rule": "at most 3 per cell; (a) rank by validation point improvement of the primary metric among "
        "candidates whose plain 95% validation lower bound is above 0; (b) rank by validation MSE-delta point "
        "improvement vs line-only among candidates whose plain 95% validation lower bound is above 0",
        "K": {
            "screen_planned": 75,
            "screen_used": k_screen,
            "drops": {g: d["decision"] for g, d in cov.items() if d["decision"] == "DROPPED"},
            "K_h": K_H,
            "holdout_alpha_one_sided": 0.05 / K_H,
            "holm_holdout_family": K_H,
        },
        "coverage_decisions": cov,
        "verdict_price": nc.verdict_price(),
        "price_grid_premium_cents": [round(100 * p) for p in nc.PRICE_GRID],
        "maker_reference": "fill at fair minus 1 cent, zero fee, fill not assured",
        "bootstrap": {"method": "date-clustered", "resamples": N_BOOT, "seed": BOOT_SEED},
        "shuffled_plumbing": {
            "seeds": list(SHUFFLE_SEEDS),
            "definition": "permute each candidate's feature block within date, outcome/v7.1/close tied per row; V6 "
            "permutes v7.1's probability within date and is scored vs a constant train base rate; (b) is scored vs "
            "a gap-only reference fit with the same model and alpha",
            "leak_suspect_if": "more than 10% of candidates show a plain 95% lower bound above 0 for any seed; then "
            "status LEAK_SUSPECT, the holdout is not read",
        },
        "prior_reads_charged": [
            {
                "rule": "cfb-v6-residual-rule-1",
                "window": "validation 2022-11-12..2024-11-14",
                "verdict": "NO PICK",
            },
            {"rule": "v6 market check / v6.1 / v6.2", "window": "holdout 2024-11-15+", "verdict": "no edge"},
            {
                "rule": "cfb-v7-holdout-rule-1",
                "window": "holdout 2024-11-15+",
                "verdict": "PASS vs v5, NO_MARKET_SKILL",
            },
            {
                "rule": "cfb-v71-holdout-rule-1",
                "window": "holdout 2024-11-15+ (second read)",
                "verdict": "NOT_CONFIRMED",
            },
            {
                "rule": "cfb_totals_sources_rule",
                "window": "2023-2025 openers",
                "verdict": "NOT_WORTH_BUILDING x2, INSUFFICIENT_DATA",
            },
            {"rule": "v5.1 prereg", "window": "forward", "verdict": "see its file"},
        ],
        "prior_reads_K_note": "each prior read's own K is not restated here; see its rule file",
        "no_go_conditions": [
            (
                "(a) is NO-IMPROVEMENT unless the holdout K_h-adjusted (alpha 0.05/15, one-sided) lower bound of the "
                "candidate's primary-metric improvement over v7.1 is above 0"
            ),
            (
                "(b) is NO-GO unless the K_h-adjusted lower bounds are above 0 for BOTH the fee-netted ROI at 52.75 cents "
                "all-in AND the MSE delta vs line-only, with at least 100 holdout bets; fewer than 100 bets is "
                "INSUFFICIENT-N, never a pass"
            ),
            (
                "never a pass: a point estimate; a validation-only pass; a subgroup-only pass; a pass vs v5.2 but not "
                "v7.1; a re-read after any rule edit; a group whose coverage rule changed after outcomes were seen"
            ),
        ],
        "holdout": "read once per rule sha, logged in read_log.jsonl before scoring; every GO is PROVISIONAL "
        "(confirmation: the never-read 2014-2015 backcast where inputs exist, then a new 2027 forward gate id "
        "ncaaf-feature-lab-2027-gate-1; v7.1's 2027 gate is never edited)",
        "carry_over": CARRY_OVER,
        "pre_pin_decisions": "logged in T2-NOTES.md D1-D12: V2 cap keeps totals; V1/V2 implied mu from v7.1's pinned "
        "stage 2 (no refit); N8 dropped; postseason flag from ESPN season type else date; normal-shift probabilities;"
        " (b) includes the v7.1 gap; shuffle permutes feature blocks; coverage = majority of a group's columns "
        "non-null; FBS-only N9/N10 fields are 0 on FCS games",
    }


def cmd_rule(_: argparse.Namespace) -> int:
    rule = rule_payload()
    nc.write_json(RULE_PATH, rule)
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    RULE_SHA_PATH.write_text(f"{sha}  rule_feature_lab_261127.json\n", encoding="utf-8", newline="\n")
    print(sha, "K screen", rule["K"]["screen_used"])
    return 0


def rule_sha_ok() -> tuple[bool, str, str]:
    sha = nc.canonical_sha256(json.loads(RULE_PATH.read_text(encoding="utf-8")))
    stamp = RULE_SHA_PATH.read_text(encoding="utf-8").split()[0]
    return sha == stamp, sha, stamp


def cmd_verify_pin(_: argparse.Namespace) -> int:
    upstream = HOLDOUT_JSON.exists() and json.loads(HOLDOUT_JSON.read_text(encoding="utf-8")).get("status")
    if not RULE_PATH.exists() and upstream == "NOT_RUN_UPSTREAM":
        print("NOT_RUN_UPSTREAM")
        return 0
    ok, sha, stamp = rule_sha_ok()
    print(json.dumps({"ok": ok, "recomputed": sha, "stamp": stamp}))
    return 0 if ok else 2


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


def pin_guard() -> str:
    """Exit 2 unless the rule hash matches its stamp, the rule is committed, unmodified and an ancestor of HEAD, the
    library matches the pinned sha, and every input audit is prior-season."""
    ok, sha, _ = rule_sha_ok()
    if not ok:
        print("rule sha256 differs from its stamp", file=sys.stderr)
        raise SystemExit(2)
    rel = RULE_PATH.relative_to(REPO).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    anc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit or "HEAD~0", "HEAD"], cwd=REPO, check=False
    )
    dirty = _git("status", "--porcelain", "--", rel, RULE_SHA_PATH.relative_to(REPO).as_posix())
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    lib_ok = LIBRARY.exists() and nc.file_sha256(LIBRARY) == rule["library_sha256"]
    man_ok = nc.file_sha256(LIB_MANIFEST) == rule["library_manifest_sha256"]
    if not (ok and commit and anc.returncode == 0 and not dirty and lib_ok and man_ok):
        print(
            json.dumps(
                {
                    "sha_ok": ok,
                    "committed": bool(commit),
                    "ancestor": anc.returncode == 0,
                    "dirty": dirty,
                    "library_ok": lib_ok,
                    "manifest_ok": man_ok,
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(2)
    nc.assert_prior_season_audit(json.loads(LIB_MANIFEST.read_text(encoding="utf-8"))["prior_season_audit"])
    return sha


def read_log_has(sha: str) -> bool:
    if not READ_LOG.exists():
        return False
    for ln in READ_LOG.read_text(encoding="utf-8").splitlines():
        if ln.strip() and json.loads(ln).get("rule_sha256") == sha:
            return True
    return False


# ================================================================================================ pipeline
def pipeline(
    d: Data,
    cands: list[Cand],
    *,
    out_dir: Path,
    sha: str,
    files_audit: Mapping[str, Any],
    join_tv: Mapping[str, Any],
    holdout_join: Any,
    synthetic: bool,
) -> dict[str, Any]:
    """Shuffle -> screen -> shortlist -> (holdout_join(); one logged read) -> results. ``holdout_join`` is called
    only after the shortlist is fixed; it returns the holdout outcome-join audit and fills d.margin/d.total."""
    t0 = time.time()
    shuf = shuffled_plumbing(d, cands)
    nc.write_json(out_dir / SHUFFLED.name, {"rule_sha256": sha, "synthetic": synthetic, **shuf})
    print(f"shuffle done {time.time() - t0:.0f}s worst share {shuf['worst_share']:.3f}", flush=True)
    audit_tv = nc.prior_season_audit(files_audit, join_tv)
    if shuf["leak_suspect"]:
        res = {
            "status": "LEAK_SUSPECT",
            "rule_sha256": sha,
            "offending": [r["passing"] for r in shuf["runs"]],
            "prior_season_audit": audit_tv,
            "synthetic": synthetic,
        }
        nc.write_result_json(out_dir / HOLDOUT_JSON.name, res)
        return res
    rows = screen(d, cands)
    short = shortlist(rows)
    scr = {
        "rule_sha256": sha,
        "synthetic": synthetic,
        "K_screen": len(cands),
        "rows": rows,
        "shortlist": short,
        "prior_season_audit": audit_tv,
    }
    nc.write_result_json(out_dir / SCREEN_JSON.name, scr)
    md = render_screen(scr)
    nc.assert_no_american_odds(md)
    (out_dir / SCREEN_MD.name).write_text(md, encoding="utf-8", newline="\n")
    print(f"screen done {time.time() - t0:.0f}s shortlist {short}", flush=True)
    join_h = holdout_join(short)
    ho = holdout_scores(d, cands, short)
    preds = ho.pop("preds")
    _save_preds(out_dir, d, preds, synthetic)
    verdicts = {}
    for cell in CELLS:
        rs = [r for r in ho["results"] if r["cell"] == cell]
        if not rs:
            verdicts[cell] = "NO-IMPROVEMENT" if cell.startswith("a_") else "NO-GO"
            continue
        vs = [r["verdict"] for r in rs]
        good = "IMPROVES-MODEL-PROVISIONAL" if cell.startswith("a_") else "GO-PROVISIONAL"
        verdicts[cell] = good if good in vs else ("NO-IMPROVEMENT" if cell.startswith("a_") else "NO-GO")
    merged = _b().merge_join_audits(join_tv, join_h)
    res = {
        "status": "OK",
        "rule_sha256": sha,
        "synthetic": synthetic,
        "shortlist": short,
        "verdicts": verdicts,
        "K_screen": len(cands),
        "K_h": K_H,
        **ho,
        "prior_season_audit": nc.prior_season_audit(files_audit, merged),
        "carry_over": CARRY_OVER,
        "coverage_summary": coverage_summary(),
    }
    nc.write_result_json(out_dir / HOLDOUT_JSON.name, res)
    card = render_card(res, scr, shuf)
    nc.assert_no_american_odds(card)
    (out_dir / CARD_MD.name).write_text(card, encoding="utf-8", newline="\n")
    print(f"holdout + card done {time.time() - t0:.0f}s verdicts {verdicts}", flush=True)
    return res


def coverage_summary() -> str:
    cov = json.loads(LIB_MANIFEST.read_text(encoding="utf-8"))["coverage_decisions"]
    parts = [f"{g} {d['decision']}" for g, d in cov.items() if d["decision"] != "KEEP"]
    return "; ".join(parts) + "; every other group KEEP" if parts else "every group KEEP"


def _save_preds(out_dir: Path, d: Data, preds: Mapping[str, np.ndarray], synthetic: bool) -> None:
    import pandas as pd

    df = pd.DataFrame({"event_id": d.fr.event_id, "window": d.fr.window, **{k: v for k, v in preds.items()}})
    path = (out_dir / HOLDOUT_PREDS.name) if synthetic else HOLDOUT_PREDS
    df[df["window"] == "holdout"].to_parquet(path, index=False)


def files_audit_from_manifest() -> dict[str, Any]:
    man = json.loads(LIB_MANIFEST.read_text(encoding="utf-8"))
    return {k: dict(v) for k, v in man["prior_season_audit"]["files"].items()}


def synthetic_outcomes(fr: Frame, seed: int = 7, truth: str = "v71") -> tuple[np.ndarray, np.ndarray]:
    """Pure noise around v7.1 (the (a) null) or around the ESPN close (the (b) null; v7.1 where no close). Never an
    outcome."""
    rng = np.random.default_rng(seed)
    mu = fr.base["v71_mu"].to_numpy(float)
    tot = fr.base["v71_tot"].to_numpy(float)
    if truth in ("close", "gapdrift"):
        cm, ct = fr.base["close_home_margin"].to_numpy(float), fr.base["close_total"].to_numpy(float)
        gm, gt = mu - cm, tot - ct
        mu, tot = np.where(np.isfinite(cm), cm, mu), np.where(np.isfinite(ct), ct, tot)
        if (
            truth == "gapdrift"
        ):  # the v7.1 gap carries signal on train rows only (a decaying-slope null for (b))
            tr = fr.window == "train"
            mu = mu + np.where(tr & np.isfinite(gm), 0.3 * np.nan_to_num(gm), 0.0)
            tot = tot + np.where(tr & np.isfinite(gt), 0.3 * np.nan_to_num(gt), 0.0)
    return np.round(mu + rng.normal(0, 15.0, len(mu))), np.round(
        np.maximum(tot + rng.normal(0, 14.0, len(tot)), 3)
    )


def cmd_dryrun(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    if under_repo_outputs(out_dir):
        raise SystemExit("dry-run output must not be the committed outputs dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    fr = load_frame()
    man = json.loads(LIB_MANIFEST.read_text(encoding="utf-8"))
    cands = build_candidates(man["features"], man["coverage_decisions"])
    m, t = synthetic_outcomes(fr, args.seed, args.truth)
    d = Data(fr, m, t)
    fake = {
        "source": "synthetic (no outcome joined)",
        "source_sha256": "",
        "n_joined": 0,
        "max_season": 0,
        "max_kickoff_utc": "",
        "n_current_season": 0,
    }
    pipeline(
        d,
        cands,
        out_dir=out_dir,
        sha="DRYRUN",
        files_audit=files_audit_from_manifest(),
        join_tv=fake,
        holdout_join=lambda _s: fake,
        synthetic=True,
    )
    return 0


def under_repo_outputs(p: Path) -> bool:
    q = p.resolve()
    return q == OUT.resolve() or OUT.resolve() in q.parents


def cmd_run(_: argparse.Namespace) -> int:
    sha = pin_guard()
    if read_log_has(sha):
        print("the holdout was already read under this rule sha; refused", file=sys.stderr)
        return 2
    fr = load_frame()
    rule = json.loads(RULE_PATH.read_text(encoding="utf-8"))
    man = json.loads(LIB_MANIFEST.read_text(encoding="utf-8"))
    cands = build_candidates(man["features"], man["coverage_decisions"])
    if len(cands) != rule["K"]["screen_used"]:
        raise SystemExit(2)
    tv = fr.window != "holdout"
    out_tv, join_tv = nc.join_outcomes(fr.event_id[tv].tolist())
    margin = np.full(len(fr.event_id), np.nan)
    total = np.full(len(fr.event_id), np.nan)
    for i in np.where(tv)[0]:
        margin[i] = out_tv[fr.event_id[i]]["margin"]
        total[i] = out_tv[fr.event_id[i]]["total"]
    d = Data(fr, margin, total)

    def holdout_join(short: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        entry = {
            "rule_sha256": sha,
            "shortlist": short,
            "read_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "head": _git("rev-parse", "HEAD"),
        }
        READ_LOG.parent.mkdir(parents=True, exist_ok=True)
        with READ_LOG.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        ho = fr.window == "holdout"
        out_h, join_h = nc.join_outcomes(fr.event_id[ho].tolist())
        for i in np.where(ho)[0]:
            margin[i] = out_h[fr.event_id[i]]["margin"]
            total[i] = out_h[fr.event_id[i]]["total"]
        return join_h

    pipeline(
        d,
        cands,
        out_dir=OUT,
        sha=sha,
        files_audit=files_audit_from_manifest(),
        join_tv=join_tv,
        holdout_join=holdout_join,
        synthetic=False,
    )
    return 0


# ================================================================================================ rendering
def _f(x: Any, nd: int = 4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _ci(s: Mapping[str, Any], nd: int = 4) -> str:
    return f"{_f(s['estimate'], nd)} [{_f(s['ci95'][0], nd)}, {_f(s['ci95'][1], nd)}]"


def render_screen(scr: Mapping[str, Any]) -> str:
    lines = [
        "# NCAAF feature lab: validation screen (quick-261127-3kq T2)",
        "",
        (
            f"Rule sha256 `{scr['rule_sha256']}`. K screen = {scr['K_screen']}. Validation window only; plain 95% "
            "date-clustered CIs (4000 resamples, seed 17). Improvement = comparator loss minus candidate loss, so "
            "positive is better. Selection and scoring both use validation, so these intervals are optimistic."
        ),
        "",
        CARRY_OVER,
        "",
        "| Cell | Candidate | Chosen | Improvement [95% CI] | n | Holm p (screen) |",
        "|---|---|---|---|---|---|",
    ]
    for r in scr["rows"]:
        p = r["primary"]
        lines.append(
            f"| {r['cell']} | {r['candidate']} | {json.dumps(r['chosen'], sort_keys=True)} | {_ci(p)} | {p['n']} | "
            f"{_f(p.get('holm_p_screen'), 3)} |"
        )
    lines += ["", "Shortlist (at most 3 per cell, plain 95% lower bound above 0):", ""]
    for c, s in scr["shortlist"].items():
        lines.append(f"- {c}: {', '.join(s) if s else 'none'}")
    return "\n".join(lines) + "\n"


def mde_hit_points(n: int) -> float | None:
    from scipy.stats import norm

    if n <= 0:
        return None
    return 100 * (norm.ppf(1 - 0.05 / K_H) + norm.ppf(0.8)) * 0.5 / math.sqrt(n)


def render_card(res: Mapping[str, Any], scr: Mapping[str, Any], shuf: Mapping[str, Any]) -> str:
    from scipy.stats import norm

    refs = res["references"]
    lines = [
        "# NCAAF feature lab card (quick-261127-3kq Task 2)",
        "",
        (
            f"Rule `ncaaf-feature-lab-rule-1`, sha256 `{res['rule_sha256']}`. Status {res['status']}. "
            f"K screen = {res['K_screen']}, K_h = {res['K_h']} (one-sided alpha 0.05/15 on the locked holdout, Holm over "
            "15 reported alongside). Prior seasons only (2016-2025); no current-season game is used anywhere."
        ),
        "",
        "## Verdict per cell",
        "",
        "| Cell | Verdict | Shortlist |",
        "|---|---|---|",
    ]
    for cell, v in res["verdicts"].items():
        lines.append(
            f"| {cell} | {v} | {', '.join(res['shortlist'].get(cell, [])) or 'none passed the screen'} |"
        )
    lines += [
        "",
        (
            "Every IMPROVES-MODEL or GO here is PROVISIONAL: every lined window 2016-2025 has been read before. "
            "Confirmation is the never-read 2014-2015 backcast where the inputs exist (the ESPN play-by-play for 2013-2015 "
            "is not held, so play-by-play groups cannot be backcast), then a new 2027 forward gate "
            "`ncaaf-feature-lab-2027-gate-1`. v7.1's 2027 gate is not edited."
        ),
        "",
        "## Locked holdout (one logged read)",
        "",
        "| Cell | Candidate | Improvement [95% CI] | Lower bound at 0.05/15 | p | Holm p (15) | Extra | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res["results"]:
        p = r["primary"]
        extra = ""
        if r["cell"].startswith("b_"):
            roi = r["roi_net_verdict"]
            extra = (
                f"{r['n_bets']} bets at abs(pred) >= {r['threshold']:g}; ROI net at 52.75c all-in "
                f"{_f(100 * roi['estimate'], 2)}% (bound {_f(100 * roi['lower_bound'], 2)}%); MDE hit "
                f"{_f(mde_hit_points(r['n_bets']), 1)} points; MSE delta vs the v7.1-gap-only reference "
                f"{_f(r.get('mse_delta_vs_gap_only'))}"
            )
        else:
            se = (p["ci95"][1] - p["ci95"][0]) / (2 * 1.96)
            mde = (norm.ppf(1 - 0.05 / K_H) + norm.ppf(0.8)) * se
            extra = f"MDE at n {p['n']}: {_f(mde)}"
        lines.append(
            f"| {r['cell']} | {r['candidate']} | {_ci(p)} | {_f(p['lower_bound'])} | {_f(p['p_one_sided'], 4)} | "
            f"{_f(p['holm_p_kh15'], 4)} | {extra} | {r['verdict']} |"
        )
    if not res["results"]:
        lines.append("| all | none shortlisted | | | | | | NO-IMPROVEMENT / NO-GO |")
    abl = [r for r in res["results"] if r.get("ablation_drop_one_group")]
    if not abl:
        lines += [
            "",
            "No joint model (J1/J2) was shortlisted in a spread or total cell, so no drop-one-group ablation ran.",
        ]
    if abl:
        lines += ["", "## Drop-one-group ablations of shortlisted joint models (holdout, descriptive)", ""]
        for r in abl:
            a = r["ablation_drop_one_group"]
            worst = sorted(a["drop_one"].items(), key=lambda kv: -(kv[1]["loss_from_dropping"] or 0.0))[:5]
            lines.append(
                f"- {r['cell']} {r['candidate']}: full improvement {_f(a['full'])}; largest losses from dropping "
                + ", ".join(f"{g} {_f(v['loss_from_dropping'])}" for g, v in worst)
            )
    lines += [
        "",
        "## K, coverage and multiplicity",
        "",
        f"- Coverage decisions (pre-pin, null rates only): {res.get('coverage_summary', 'n/a')}.",
        "- Holdout family K_h = 15 is fixed whatever the shortlist size (alpha 0.05/15 one-sided; Holm over 15).",
    ]
    mm, tm = refs["margin_mae"], refs["total_mae"]
    lines += [
        "",
        "## Honest gap statement (holdout, identical rows)",
        "",
        (
            f"- Margin MAE: v7.1 {_f(mm['v71_mu'])}, served v5.2 {_f(mm['v5_mu'])}, ESPN close "
            f"{_f(mm['close_home_margin'])} (n {mm['n_common']})."
        ),
        (
            f"- Total MAE: v7.1 {_f(tm['v71_tot'])}, v5.2 {_f(tm['v5_tot'])}, ESPN close {_f(tm['close_total'])} "
            f"(n {tm['n_common']})."
        ),
    ]
    for r in res["results"]:
        dt = r.get("detail", {})
        if "mae_candidate" in dt:
            lines.append(
                f"- {r['cell']} {r['candidate']}: candidate MAE {_f(dt['mae_candidate'])} vs v7.1 "
                f"{_f(dt['mae_v71'])} on its rows."
            )
    lines += [
        "",
        "## Shuffled plumbing",
        "",
        (
            f"Worst share of candidates with a plain 95% lower bound above 0 under within-date permutation: "
            f"{_f(shuf['worst_share'], 3)} (leak threshold {shuf['leak_threshold_share']})."
        ),
        "",
        "## Caveats",
        "",
        f"- {CARRY_OVER}",
        "- CFBD values (SP+, polls, priors, coaches, venues) are current-revised, not as-published.",
        "- ESPN lines are closes with no quote timestamp; 2024 onward is a single book.",
        "- Every lined window 2016-2025 has been read before (v6, v7, v7.1, totals sources).",
        "- The EP model behind N6 is fit on train-window plays only and frozen.",
        (
            "- Prices are shown as percent or cents only; the verdict price is 51 cents plus a 1.749-cent taker fee "
            "(52.75 cents all-in); the maker reference (49 cents, zero fee) is fill not assured."
        ),
        "",
        "## Prior reads charged",
        "",
        (
            "v6 residual (NO PICK), v6 market/v6.1/v6.2 (no edge), v7 holdout (PASS vs v5, NO_MARKET_SKILL), v7.1 "
            "(NOT_CONFIRMED), totals sources (NOT_WORTH_BUILDING, INSUFFICIENT_DATA), v5.1 prereg."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rule")
    sub.add_parser("verify-pin")
    dr = sub.add_parser("dryrun")
    dr.add_argument("--out", required=True)
    dr.add_argument("--seed", type=int, default=7)
    dr.add_argument("--truth", choices=("v71", "close", "gapdrift"), default="v71")
    sub.add_parser("run")
    args = ap.parse_args()
    return {"rule": cmd_rule, "verify-pin": cmd_verify_pin, "dryrun": cmd_dryrun, "run": cmd_run}[args.cmd](
        args
    )


if __name__ == "__main__":
    raise SystemExit(main())
