"""NCAAB line-anchored rebuild and ensemble (quick 261127-inv-ncaab-line-ensemble). Research only.

Question: the ESPN closing line is the most accurate NCAAB predictor we hold; the served margin (v7) and total (v6)
trail it. Does (1) a precision-weighted blend of served + line, or (2) line + a ridge / GBM residual over the
point-in-time phase-1 feature library beat the line alone, and what does (3) a residual-distribution pmf give for
cover / over / win probabilities? (4) Honest check on prior seasons, then ONE logged read of settled 2026-27 games.

Nothing served / promoted / config / calibrator / ledger / buyer state / src is touched. The ledger is read only
through the forward modules (sqlite mode=ro) and only via their committed outcome-free extracts.

Stages (OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, single process):
    discover                     prior seasons only (<= 2025-26): fits on the phase-1 train window, spec choice on
                                 validation only, honest check on the phase-1 holdout (already read -> PROVISIONAL)
    pin / verify-pin             addendum (frozen fits + chosen specs + K) and its sha256 stamp
    coverage                     outcome-free coverage + MDE of each pinned family member on 2026-27
    read --allow-2027-outcomes   ONE logged read of settled 2026-27 games (<= 2026-11-26)

Anchors. The ESPN close is stamped at tip, after every served decision: it is used for ACCURACY only, labelled
tip-time. The PnL rule never sees it: its anchor is the market-implied centre backed out of the key's own two-sided
Polymarket quote at decision time (weights fitted on the close are transferred to that centre; stated in the pin).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FWD = HERE.parent / "forward_261127"
CHAL = HERE.parent / "challenger_261127"
for _p in (FWD, CHAL):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import challenger as ch  # imported unchanged
import forward as fw
import forward_accuracy as fa
import forward_pnl as fp

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "inv_ensemble_261127"
DISCOVERY_PATH = OUT / "discovery.json"
FITS_PATH = OUT / "frozen_fits.json"
COVERAGE_PATH = OUT / "coverage_mde.json"
PLUMBING_PATH = OUT / "plumbing.json"
NULL_PATH = OUT / "plumbing_null_dryrun.json"  # outcome-free: synthetic actuals
RESULT_PATH = OUT / "read_result.json"
READ_LOG = OUT / "read_log.jsonl"
ADD_PATH = HERE / "addendum_inv_ensemble_261127.json"
ADD_STAMP = HERE / "addendum_inv_ensemble_261127.sha256"
ADD_REL = "scripts/ncaab_research/inv_ensemble_261127/addendum_inv_ensemble_261127.json"
ADD_STAMP_REL = "scripts/ncaab_research/inv_ensemble_261127/addendum_inv_ensemble_261127.sha256"
QUOTES_PATH = fp.QUOTES_PATH

MARKETS = ("spread", "total")
GROUPS = {
    "spread": ("V1", "V2", "V3", "V4", "V5", "V7", "V8", "N1", "N2", "N3", "N4", "N5", "N9", "N10", "N11"),
    "total": ("V1", "V2", "V4", "V6", "V7", "V8", "N1", "N2", "N3", "N4", "N5", "N9", "N10", "N11"),
}
NOT_BUILDABLE_2027 = {
    "V9": "prior-season rating x returning/transfer minutes: needs 2026-27 player-feature rows (absent locally)",
    "N6": "bench / minutes concentration: 2026-27 player lists not built",
    "N7": "availability (P1): 2026-27 player-feature rows absent",
    "N8": "continuity / returning production: CBBD / player rows absent for 2026-27",
    "N12": "early-season prior from returning minutes: same player rows",
    "N13": "height / tenure: CBBD roster not held for 2026-27",
    "N15": "AP poll points: CBBD rankings not fetched for 2026-27",
    "J1/J2": "need the full library incl. the groups above",
    "shot zones / garbage time": "play-by-play (ESPN terms decision pending; CBBD quota)",
    "KenPom / Torvik / EvanMiya": "subscription / cbbdata account absent",
    "decision-time ESPN line": "no timestamped line feed; the ESPN open has no timestamp",
}
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
OLS_ALPHA = 1e-6
GBM_PARAMS = {
    "g1": {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 200,
           "l2_regularization": 1.0, "early_stopping": False, "random_state": 0},
    "g2": {"max_iter": 150, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 400,
           "l2_regularization": 1.0, "early_stopping": False, "random_state": 0},
}  # fmt: skip
OFFSETS = (-10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0)  # synthetic lines around the close for the pmf choice
SPREAD_BUCKETS = (5.0, 10.0, 15.0)  # |close| edges
TOTAL_BUCKETS = (135.0, 145.0, 155.0)  # close total edges
Q_GRID = np.linspace(0.0, 1.0, 1001)
BOOT = fw.BOOT
N_MIN_DATES = 10
PLUMB_SEEDS = 400
STOP_MARGIN = 0.05  # stop line = max(10%, null baseline + 5 points); a real leak drives the share toward 100%
LAST_GAME_DAY = fw.LAST_GAME_DAY  # 2026-11-26: game days from 11-27 are W3 of addendum-4, not read here
FAMILY = (
    "F1_total_mae_candS_vs_served",
    "F2_total_mae_candS_vs_served_S0",
    "F3_margin_mae_candS_vs_served",
    "F4_win_brier_candL_vs_served",
    "F5_over_brier_candS_vs_served",
    "F6_total_mae_pit_centre_vs_served",
)
K = len(FAMILY)


# ============================================================================================ small helpers
def jsonable(o: Any) -> Any:
    return ev._jsonable(o)


def write_json(path: Path, obj: Any) -> None:
    fw.write_json(path, obj)


def line_col(market: str) -> str:
    return "line_spread_home" if market == "spread" else "line_total"


def served_col(market: str) -> str:
    return "served_mu_margin" if market == "spread" else "served_mu_total"


def actual_col(market: str) -> str:
    return "actual_margin" if market == "spread" else "actual_total"


def outcome_at(actual: np.ndarray, line: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(actual) | np.isnan(line), np.nan,
                    np.where(actual > line, 1.0, np.where(actual < line, 0.0, np.nan)))  # fmt: skip


def paired(dates: np.ndarray, d: np.ndarray) -> dict[str, Any]:
    """Mean of (baseline loss - candidate loss), date-clustered: > 0 = candidate more accurate."""
    return fa.paired_stat(np.asarray(dates), np.asarray(d, float))


# ============================================================================================ distributions
@dataclass
class Dist:
    """Residual distribution r = actual - mu. kind: normal | t8 | empirical | bucket."""

    kind: str
    sigma: float
    quantiles: list[float] | None = None
    bucket_edges: list[float] | None = None
    bucket_sigma: list[float] | None = None  # (n_buckets + 1) x {early28 0, 1} flattened: index 2*b + e
    market: str = "spread"

    def sig(self, line: np.ndarray, early: np.ndarray) -> np.ndarray:
        if self.kind != "bucket":
            return np.full(len(line), self.sigma)
        key = np.abs(line) if self.market == "spread" else line
        b = np.searchsorted(np.asarray(self.bucket_edges), np.nan_to_num(key, nan=0.0), side="right")
        e = np.nan_to_num(early, nan=0.0).astype(int)
        return np.asarray(self.bucket_sigma)[2 * b + e]

    def cdf(self, x: np.ndarray, line: np.ndarray, early: np.ndarray) -> np.ndarray:
        from scipy import stats

        x = np.asarray(x, float)
        if self.kind == "normal":
            return stats.norm.cdf(x / self.sigma)
        if self.kind == "t8":
            return stats.t.cdf(x / (self.sigma * math.sqrt(6.0 / 8.0)), df=8)
        if self.kind == "empirical":
            q = np.asarray(self.quantiles)
            return np.interp(x, q, Q_GRID, left=0.0, right=1.0)
        return stats.norm.cdf(x / self.sig(line, early))

    def p_above(self, mu: np.ndarray, L: np.ndarray, line_ctx: np.ndarray, early: np.ndarray) -> np.ndarray:
        """P(actual > L | mean mu); integer L: pushes removed (actual in (L-0.5, L+0.5) counts as a push)."""
        mu, L = np.asarray(mu, float), np.asarray(L, float)
        integer = np.mod(L, 1.0) == 0
        above_int = 1.0 - self.cdf(L + 0.5 - mu, line_ctx, early)
        below_int = self.cdf(L - 0.5 - mu, line_ctx, early)
        above_half = 1.0 - self.cdf(L - mu, line_ctx, early)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(integer, above_int / np.maximum(above_int + below_int, 1e-12), above_half)

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Dist:
        return cls(**d)


def fit_dists(resid: np.ndarray, line: np.ndarray, early: np.ndarray, market: str) -> dict[str, Dist]:
    r = resid[~np.isnan(resid)]
    sd = float(np.std(r))
    edges = list(SPREAD_BUCKETS if market == "spread" else TOTAL_BUCKETS)
    key = np.abs(line) if market == "spread" else line
    b = np.searchsorted(np.asarray(edges), np.nan_to_num(key, nan=0.0), side="right")
    e = np.nan_to_num(early, nan=0.0).astype(int)
    sig = []
    for bi in range(len(edges) + 1):
        for ei in (0, 1):
            m = (b == bi) & (e == ei) & ~np.isnan(resid)
            sig.append(float(np.std(resid[m])) if m.sum() >= 200 else sd)
    return {
        "normal": Dist("normal", sd, market=market),
        "t8": Dist("t8", sd, market=market),
        "empirical": Dist(
            "empirical", sd, quantiles=[float(v) for v in np.quantile(r, Q_GRID)], market=market
        ),
        "bucket": Dist("bucket", sd, bucket_edges=edges, bucket_sigma=sig, market=market),
    }


# ============================================================================================ designs
def b_templates(rule: dict) -> dict[tuple[str, str], tuple[Any, str]]:
    """(market, group) -> (phase-1 target-b candidate template, validation-chosen grid)."""
    screen = json.loads(fw.PHASE1_SCREEN.read_text(encoding="utf-8"))
    grid = {e["id"]: e.get("grid") for e in screen["entries"]}
    cands = {c.cid: c for c in ev.build_candidates(rule)}
    out = {}
    for market, groups in GROUPS.items():
        for g in groups:
            c = cands[f"b:{market}:{g}"]
            gr = grid.get(c.cid) or next(iter(c.grids))
            out[(market, g)] = (c, gr)
    return out


def extras(
    d: pd.DataFrame, market: str, served: bool, anchor: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Line-level and sample-size terms (new forms; all PIT: the line, the game count, the neutral flag)."""
    line = d[line_col(market)].to_numpy(float) if anchor is None else anchor
    nmin = d["n_min"].to_numpy(float) if "n_min" in d else np.full(len(d), np.nan)
    inv_n = 1.0 / (1.0 + np.nan_to_num(nmin, nan=0.0))
    early = np.nan_to_num(d["early28"].to_numpy(float), nan=0.0) if "early28" in d else np.zeros(len(d))
    neutral = (
        np.nan_to_num(d["neutral"].astype(float).to_numpy(), nan=0.0) if "neutral" in d else np.zeros(len(d))
    )
    out = {"line": line, "early28": early, "inv_n": inv_n, "neutral": neutral}
    if market == "spread":
        out["abs_line"] = np.abs(line)
        out["neutral_x_line"] = neutral * line
    if served:
        gap = d[served_col(market)].to_numpy(float) - line
        out.update(gap=gap, gap_x_early=gap * early, gap_x_inv_n=gap * inv_n)
    return out


@dataclass
class Spec:
    sid: str
    market: str
    family: str  # L (no served input) | S (uses the served mean)
    kind: str  # const | ols | ridge | gbm
    terms: tuple[str, ...]  # extras terms
    groups: tuple[str, ...]
    alpha: float | None = None
    gbm: str | None = None


def spec_list(market: str) -> list[Spec]:
    g = GROUPS[market]
    lx = ("line", "early28", "inv_n", "neutral") + (
        ("abs_line", "neutral_x_line") if market == "spread" else ()
    )
    gs = ("gap", "gap_x_early", "gap_x_inv_n")
    out = [
        Spec("L0", market, "L", "const", (), ()),
        Spec("LX", market, "L", "ols", lx, ()),
        Spec("B1", market, "S", "ols", ("gap",), ()),
        Spec("B2", market, "S", "ols", ("gap", "line"), ()),
        Spec("B3", market, "S", "ols", gs + ("early28", "inv_n"), ()),
    ]
    out += [Spec(f"RL_a{int(a)}", market, "L", "ridge", lx, g, alpha=a) for a in ALPHAS]
    out += [Spec(f"RS_a{int(a)}", market, "S", "ridge", lx + gs, g, alpha=a) for a in ALPHAS]
    out += [Spec(f"GL_{k}", market, "L", "gbm", lx, g, gbm=k) for k in GBM_PARAMS]
    out += [Spec(f"GS_{k}", market, "S", "gbm", lx + gs, g, gbm=k) for k in GBM_PARAMS]
    return out


def design(d: pd.DataFrame, spec: Spec, tmpl: dict, anchor: np.ndarray | None = None) -> np.ndarray:
    """Spec design. ``anchor`` replaces the close as the line (PnL: market-implied centre at decision time)."""
    if anchor is not None:
        d = d.copy()
        d[line_col(spec.market)] = anchor
    mats = []
    for g in spec.groups:
        c, gr = tmpl[(spec.market, g)]
        x, _ = ev.design(d, c.grids[gr], c, spec.market)
        mats.append(x)
    ex = extras(d, spec.market, spec.family == "S")
    mats += [ex[t][:, None] for t in spec.terms]
    return np.hstack(mats) if mats else np.zeros((len(d), 0))


@dataclass
class MeanFit:
    spec: Spec
    const: float
    fit: Any = None  # ev.Fit (ridge/ols/gbm)

    def predict_resid(self, x: np.ndarray) -> np.ndarray:
        if self.spec.kind == "const":
            return np.full(len(x), self.const)
        return self.fit.predict(x)


def fit_mean(spec: Spec, x: np.ndarray, y: np.ndarray) -> MeanFit:
    if spec.kind == "const":
        return MeanFit(spec, float(np.mean(y)))
    if spec.kind == "gbm":
        return MeanFit(spec, float(np.mean(y)), ev.fit_gbm(x, y, GBM_PARAMS[spec.gbm]))
    return MeanFit(
        spec, float(np.mean(y)), ev.fit_ridge(x, y, OLS_ALPHA if spec.kind == "ols" else spec.alpha)
    )


def meanfit_json(mf: MeanFit, x_cols: int) -> dict[str, Any]:
    out: dict[str, Any] = {"spec": jsonable(mf.spec.__dict__), "const": mf.const, "n_cols": x_cols}
    if mf.spec.kind in ("ols", "ridge"):
        out["ridge"] = fw.Ridge.from_fit(mf.fit).to_json()
    elif mf.spec.kind == "gbm":
        raise ValueError("a GBM spec cannot be frozen as JSON; it was never chosen (see discovery.json)")
    return out


def meanfit_from_json(d: dict[str, Any]) -> MeanFit:
    spec = Spec(**{k: (tuple(v) if k in ("terms", "groups") else v) for k, v in d["spec"].items()})
    if spec.kind == "const":
        return MeanFit(spec, float(d["const"]))
    r = fw.Ridge.from_json(d["ridge"])
    return MeanFit(spec, float(d["const"]), ev.Fit(ev.Scaler(r.mu, r.sd), r.ymean, beta=r.beta))


# ============================================================================================ discovery frame
def lib_frame() -> tuple[dict, pd.DataFrame]:
    rule, j = fw.phase1_joined()  # guarded phase-1 path; asserts no 2027 rows
    j = j.copy()
    j["actual_margin"] = j["line_spread_home"] + j["y_b_spread"]
    j["actual_total"] = j["line_total"] + j["y_b_total"]
    return rule, j


def market_rows(j: pd.DataFrame, market: str, need_served: bool) -> pd.DataFrame:
    ok = j[line_col(market)].notna() & j[actual_col(market)].notna()
    if need_served:
        ok &= j[served_col(market)].notna()
    return j.loc[ok].reset_index(drop=True)


def score_rows(d: pd.DataFrame, market: str, mu: np.ndarray, dist: Dist) -> dict[str, np.ndarray]:
    """Per-row losses: abs / squared error, cover-or-over Brier at the close, win Brier (spread), offset Brier."""
    act = d[actual_col(market)].to_numpy(float)
    line = d[line_col(market)].to_numpy(float)
    early = np.nan_to_num(d["early28"].to_numpy(float), nan=0.0)
    out = {"ae": np.abs(act - mu), "se": (act - mu) ** 2}
    o = outcome_at(act, line)
    out["brier_close"] = (dist.p_above(mu, line, line, early) - o) ** 2
    offs = []
    for dlt in OFFSETS:
        L = line + dlt
        offs.append((dist.p_above(mu, L, line, early) - outcome_at(act, L)) ** 2)
    out["brier_offsets"] = np.nanmean(np.vstack(offs), axis=0)
    if market == "spread":
        ow = outcome_at(act, np.zeros(len(act)))
        out["brier_win"] = (dist.p_above(mu, np.zeros(len(act)), line, early) - ow) ** 2
    return out


def cmd_discover(_a: argparse.Namespace) -> int:
    rule, j = lib_frame()
    tmpl = b_templates(rule)
    res: dict[str, Any] = {"phase1_rule_sha256": fw.PHASE1_RULE_SHA, "windows": rule["split"], "markets": {},
                           "ideas_log": [], "not_buildable_2027": NOT_BUILDABLE_2027}  # fmt: skip
    fits_out: dict[str, Any] = {"markets": {}}
    for market in MARKETS:
        res["markets"][market], fits_out["markets"][market] = discover_market(rule, j, market, tmpl, res)
    res["ideas_tried"] = len(res["ideas_log"])
    write_json(DISCOVERY_PATH, res)
    write_json(FITS_PATH, fits_out)
    print(json.dumps({m: {k: v for k, v in r.items() if k in ("chosen_L", "chosen_S", "dist_chosen")}
                      for m, r in res["markets"].items()}, indent=1, default=str))  # fmt: skip
    return 0


def discover_market(rule: dict, j: pd.DataFrame, market: str, tmpl: dict, res: dict) -> tuple[dict, dict]:
    allrows = market_rows(j, market, False)
    srows = market_rows(j, market, True)
    va = srows[srows["window"] == "validation"].reset_index(drop=True)
    ho = srows[srows["window"] == "holdout"].reset_index(drop=True)
    act_va = va[actual_col(market)].to_numpy(float)
    dates_va = va["game_date"].to_numpy()
    out: dict[str, Any] = {"rows": {"all_line_rows_train": int((allrows["window"] == "train").sum()),
                                    "served_rows_train": int((srows["window"] == "train").sum()),
                                    "validation": len(va), "holdout": len(ho)}, "specs": {}}  # fmt: skip
    fitted: dict[str, tuple[MeanFit, int]] = {}
    preds_va: dict[str, np.ndarray] = {}
    for spec in spec_list(market):
        # L specs may use every train row with a line (2019+); S specs need the served mean (totals: 2023+)
        tr = srows if spec.family == "S" else allrows
        tr = tr[tr["window"] == "train"].reset_index(drop=True)
        ytr = (tr[actual_col(market)] - tr[line_col(market)]).to_numpy(float)
        xtr = design(tr, spec, tmpl)
        mf = fit_mean(spec, xtr, ytr)
        fitted[spec.sid] = (mf, xtr.shape[1])
        mu = va[line_col(market)].to_numpy(float) + mf.predict_resid(design(va, spec, tmpl))
        preds_va[spec.sid] = mu
        out["specs"][spec.sid] = {"family": spec.family, "kind": spec.kind, "n_train": len(tr),
                                  "validation_mae": float(np.mean(np.abs(act_va - mu))),
                                  "validation_rmse": float(np.sqrt(np.mean((act_va - mu) ** 2)))}  # fmt: skip
        if spec.kind in ("ols",) and spec.terms[:1] == ("gap",):
            beta = fw.Ridge.from_fit(mf.fit)
            out["specs"][spec.sid]["gap_weight_raw_units"] = float(beta.beta[0] / beta.sd[0])
    base_ae = np.abs(act_va - preds_va["L0"])
    for sid, mu in preds_va.items():
        s = paired(dates_va, base_ae - np.abs(act_va - mu))
        out["specs"][sid]["gain_vs_L0_mae"] = {"point": s["point"], "ci95": s["ci95"]}
        res["ideas_log"].append({"id": f"{market}:{sid}", "stage": "mean", "validation_mae":
                                 out["specs"][sid]["validation_mae"], "gain_vs_L0": s["point"],
                                 "ci95": s["ci95"]})  # fmt: skip
    for fam in ("L", "S"):
        pool = [s for s, v in out["specs"].items() if v["family"] == fam or s == "L0"]
        best = min(pool, key=lambda s: out["specs"][s]["validation_mae"])
        lb = out["specs"][best]["gain_vs_L0_mae"]["ci95"][0]
        out[f"best_{fam}"] = best
        out[f"chosen_{fam}"] = best if (best != "L0" and lb is not None and lb > 0) else "L0"
    # residual distribution: fitted on the chosen spec's TRAIN residuals, chosen on validation
    out["dist"] = {}
    dists_out: dict[str, Any] = {}
    for fam in ("L", "S"):
        sid = out[f"chosen_{fam}"]
        mf, _ = fitted[sid]
        tr = srows if mf.spec.family == "S" else allrows
        tr = tr[tr["window"] == "train"].reset_index(drop=True)
        r_tr = tr[actual_col(market)].to_numpy(float) - (
            tr[line_col(market)].to_numpy(float) + mf.predict_resid(design(tr, mf.spec, tmpl))
        )
        dists = fit_dists(r_tr, tr[line_col(market)].to_numpy(float),
                          tr["early28"].to_numpy(float), market)  # fmt: skip
        scores = {k: score_rows(va, market, preds_va[sid], dd) for k, dd in dists.items()}
        crit = "brier_offsets"
        tab = {}
        for k, sc in scores.items():
            tot = sc[crit] + (sc["brier_win"] if market == "spread" else 0.0)
            tab[k] = {"offset_brier": float(np.nanmean(sc[crit])), "close_brier": float(np.nanmean(sc["brier_close"])),
                      "win_brier": float(np.nanmean(sc["brier_win"])) if market == "spread" else None,
                      "criterion": float(np.nanmean(tot))}  # fmt: skip
            res["ideas_log"].append({"id": f"{market}:{fam}:{sid}:dist:{k}", "stage": "dist",
                                     "criterion": tab[k]["criterion"]})  # fmt: skip
        best = min(tab, key=lambda k: tab[k]["criterion"])
        base = scores["normal"][crit] + (scores["normal"]["brier_win"] if market == "spread" else 0.0)
        cand = scores[best][crit] + (scores[best]["brier_win"] if market == "spread" else 0.0)
        s = paired(dates_va, base - cand)
        chosen = best if (best != "normal" and s["ci95"][0] is not None and s["ci95"][0] > 0) else "normal"
        out["dist"][fam] = {"table": tab, "best": best, "best_vs_normal": {"point": s["point"], "ci95": s["ci95"]},
                            "chosen": chosen}  # fmt: skip
        dists_out[fam] = dists[chosen].to_json()
    # walk-forward / per-season blend weight (descriptive): B1 refit on all served rows of seasons < s
    out["blend_weight_by_season"] = season_weights(srows, market, tmpl)
    trs = srows[srows["window"] == "train"]
    s0 = float(np.mean((trs[actual_col(market)] - trs[served_col(market)]).to_numpy(float)))
    # honest check on the phase-1 holdout (already read in phase 1 -> PROVISIONAL)
    out["holdout_check"] = holdout_check(ho, market, fitted, out, dists_out, tmpl, s0)
    fits = {fam: {"spec_id": out[f"chosen_{fam}"],
                  "mean": meanfit_json(*fitted[out[f"chosen_{fam}"]]),
                  "dist": dists_out[fam]} for fam in ("L", "S")}  # fmt: skip
    fits["L0_const"] = fitted["L0"][0].const
    fits["B1"] = meanfit_json(*fitted["B1"])
    fits["served_S0_shift"] = s0
    keep = (out["chosen_L"], out["chosen_S"], out["best_L"], out["best_S"], "L0", "B1")
    fits["objects"] = {k: meanfit_json(*v) for k, v in fitted.items() if k in keep}
    return out, fits


def season_weights(srows: pd.DataFrame, market: str, tmpl: dict) -> list[dict[str, Any]]:
    spec = next(s for s in spec_list(market) if s.sid == "B1")
    out = []
    for s in sorted(srows["season"].unique()):
        cur = srows[srows["season"] == s].reset_index(drop=True)
        y = (cur[actual_col(market)] - cur[line_col(market)]).to_numpy(float)
        x = design(cur, spec, tmpl)
        f = ev.fit_ridge(x, y, OLS_ALPHA)
        w_in = float(f.beta[0] / f.scaler.sd[0])
        prev = srows[srows["season"] < s].reset_index(drop=True)
        rec: dict[str, Any] = {"season": int(s), "n": len(cur), "w_in_season": w_in,
                               "served_source": str(cur["served_source"].iloc[0])}  # fmt: skip
        if len(prev) > 500:
            yp = (prev[actual_col(market)] - prev[line_col(market)]).to_numpy(float)
            fpv = ev.fit_ridge(design(prev, spec, tmpl), yp, OLS_ALPHA)
            mu_wf = cur[line_col(market)].to_numpy(float) + fpv.predict(x)
            k_prev = float(yp.mean())
            mu_l0 = cur[line_col(market)].to_numpy(float) + k_prev
            act = cur[actual_col(market)].to_numpy(float)
            rec.update(
                w_walk_forward=float(fpv.beta[0] / fpv.scaler.sd[0]),
                wf_mae_gain_vs_line_k=float(np.mean(np.abs(act - mu_l0)) - np.mean(np.abs(act - mu_wf))),
            )
        out.append(rec)
    return out


def holdout_check(
    ho: pd.DataFrame, market: str, fitted: dict, out: dict, dists: dict, tmpl: dict, s0_shift: float
) -> dict:
    act = ho[actual_col(market)].to_numpy(float)
    line = ho[line_col(market)].to_numpy(float)
    dates = ho["game_date"].to_numpy()
    srv = ho[served_col(market)].to_numpy(float)
    mus = {"line_raw": line, "L0_line_k": line + fitted["L0"][0].const, "served_raw": srv,
           "served_S0": srv + s0_shift}  # fmt: skip
    for fam in ("L", "S"):
        sid = out[f"chosen_{fam}"]
        mf, _ = fitted[sid]
        mus[f"cand_{fam}:{sid}"] = line + mf.predict_resid(design(ho, mf.spec, tmpl))
    mfb, _ = fitted["B1"]
    mus["B1_blend"] = line + mfb.predict_resid(design(ho, mfb.spec, tmpl))
    nd = Dist.from_json(dists["L"])
    rec: dict[str, Any] = {"n": len(ho), "n_dates": len(set(dates.tolist())), "label": "PROVISIONAL (phase-1 "
                           "holdout already read)", "mae": {}, "rmse": {}, "vs": {}}  # fmt: skip
    for k, mu in mus.items():
        rec["mae"][k] = float(np.mean(np.abs(act - mu)))
        rec["rmse"][k] = float(np.sqrt(np.mean((act - mu) ** 2)))
    for k, mu in mus.items():
        if k.startswith(("cand_", "B1")):
            for b in ("line_raw", "L0_line_k", "served_raw", "served_S0"):
                s = paired(dates, np.abs(act - mus[b]) - np.abs(act - mu))
                rec["vs"][f"{k}__vs__{b}"] = {
                    "d_mae": s["point"],
                    "ci95": s["ci95"],
                    "p_two": s["p_two_sided"],
                }
    # probability quality at the close / offsets / win with each family's chosen pmf
    rec["prob"] = {}
    for fam in ("L", "S"):
        dd = Dist.from_json(dists[fam])
        key = next(k for k in mus if k.startswith(f"cand_{fam}:"))
        sc_c, sc_b = score_rows(ho, market, mus[key], dd), score_rows(ho, market, mus["L0_line_k"], nd)
        rec["prob"][fam] = {m: {"cand": float(np.nanmean(sc_c[m])), "line_k_normal": float(np.nanmean(sc_b[m])),
                                **{x: y for x, y in paired(dates, sc_b[m] - sc_c[m]).items()
                                   if x in ("point", "ci95")}}
                            for m in sc_c if m.startswith("brier")}  # fmt: skip
    return rec


# ============================================================================================ frozen objects
def load_frozen() -> tuple[dict[str, Any], dict[str, dict[str, MeanFit]]]:
    fits = json.loads(FITS_PATH.read_text(encoding="utf-8"))
    objs = {m: {k: meanfit_from_json(v) for k, v in fits["markets"][m]["objects"].items()} for m in MARKETS}
    return fits, objs


def predict_mu(objs: dict, fits: dict, market: str, which: str, d: pd.DataFrame, tmpl: dict,
               anchor: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """which: 'L' | 'S' (chosen family specs) | 'L0' | 'B1'. Mean = anchor (close or PIT centre) + residual."""
    sid = fits["markets"][market][which]["spec_id"] if which in ("L", "S") else which
    mf = objs[market][sid]
    line = d[line_col(market)].to_numpy(float) if anchor is None else np.asarray(anchor, float)
    mu = line + mf.predict_resid(design(d, mf.spec, tmpl, anchor))
    if mf.spec.groups and "rated" in d:
        # fail closed: a feature spec on a row with no PIT feature row is a NO_CALL, never a mean-imputed guess
        rated = d["rated"].astype("boolean").fillna(False).astype(bool).to_numpy()
        mu = np.where(rated, mu, np.nan)
    return mu


def dist_of(fits: dict, market: str, fam: str) -> Dist:
    return Dist.from_json(fits["markets"][market][fam]["dist"])


def implied_centre(p_home: np.ndarray, L: np.ndarray, dist: Dist, early: np.ndarray) -> np.ndarray:
    """Mean m with P(actual > L | m) = p_home under the frozen pmf (bisection; increasing in m)."""
    p_home, L = np.asarray(p_home, float), np.asarray(L, float)
    lo, hi = L - 60.0, L + 60.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = dist.p_above(mid, L, L, early) < p_home
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return np.where(np.isnan(p_home) | np.isnan(L), np.nan, 0.5 * (lo + hi))


def market_fair_home(ask_home: np.ndarray, ask_away: np.ndarray) -> np.ndarray:
    """Two-sided quote -> fair P(home / over at the key line): midpoint of the home ask and 1 - away ask."""
    ah, aa = np.asarray(ask_home, float), np.asarray(ask_away, float)
    return np.clip(0.5 * (ah + 1.0 - aa), 0.01, 0.99)


# ============================================================================================ forward frames
def espn_close_by_event() -> dict[str, dict[str, float | None]]:
    """ESPN close (home-margin and total) plus the median close-fair home moneyline, by ESPN event id."""
    out = {}
    for r in fw.read_jsonl(fw.EXT_LINES):
        sel = r.get("selected") or {}
        hs, tl = fw._float(sel.get("home_spread_line")), fw._float(sel.get("total_line"))
        summ = ((r.get("decimal_probs") or {}).get("summary")) or {}
        out[str(r["event_id"])] = {"close_margin": None if hs is None else -hs, "close_total": tl,
                                   "ml_close_fair_home": fw._float(summ.get("median_ml_close_fair_home"))}  # fmt: skip
    return out


def orient_close(d: pd.DataFrame, closes: dict) -> pd.DataFrame:
    """Attach the ESPN close in LEDGER orientation: margin sign (and the moneyline side) flip when reversed."""
    d = d.copy()
    rev = d["espn_reversed"].astype(bool).to_numpy() if "espn_reversed" in d else np.zeros(len(d), bool)
    cm = np.array([(closes.get(str(e)) or {}).get("close_margin") for e in d["espn_event_id"]], dtype=float)
    ct = np.array([(closes.get(str(e)) or {}).get("close_total") for e in d["espn_event_id"]], dtype=float)
    ml = np.array(
        [(closes.get(str(e)) or {}).get("ml_close_fair_home") for e in d["espn_event_id"]], dtype=float
    )
    d["close_margin"] = np.where(rev, -cm, cm)
    d["close_total"] = ct
    d["ml_close_fair_home"] = np.where(rev, 1.0 - ml, ml)
    d["neutral"] = d["espn_neutral"].astype(bool).astype(float) if "espn_neutral" in d else 0.0
    return d


def served_frame(closes: dict) -> pd.DataFrame:
    """addendum-3 served cohort (one row per (model, event), game days <= 2026-11-26), close attached."""
    s = fa.load_served()
    s = s[s["no_call"].isna()].reset_index(drop=True)
    s = orient_close(s, closes)
    # the phase-1 design reads line_spread_home / line_total as the line: the close (tip-time) here
    s["line_spread_home"], s["line_total"] = s["close_margin"], s["close_total"]
    s["served_mu_margin"] = np.where(s["market_type"].isin(["spread", "moneyline"]), s["mu"], np.nan)
    s["served_mu_total"] = np.where(s["market_type"] == "total", s["mu"], np.nan)
    return s


def espn_frame(closes: dict) -> pd.DataFrame:
    e = fa.load_espn()
    e = e[e["rated"]].reset_index(drop=True)
    e["espn_reversed"] = False
    e = orient_close(e, closes)
    for a, b in (("close_margin", "line_spread_home"), ("close_total", "line_total")):
        both = e[a].notna() & e[b].notna()
        if not np.allclose(e.loc[both, a], e.loc[both, b]):
            raise AssertionError(f"ESPN cohort {b} differs from the close read here")
    return e


def key_frame(closes: dict) -> pd.DataFrame:
    """addendum-1 first-sighting spread/total keys with their decision-time two-sided quote (PnL)."""
    k = ch.key_frame()
    q = pd.DataFrame(fw.read_jsonl(QUOTES_PATH))[["pick_id", "ask_home_over", "ask_away_under"]]
    k = k.merge(q, on="pick_id", how="left")
    k = orient_close(k, closes)
    return k


# ============================================================================================ addendum
def build_addendum() -> dict[str, Any]:
    disc = json.loads(DISCOVERY_PATH.read_text(encoding="utf-8"))
    fits = json.loads(FITS_PATH.read_text(encoding="utf-8"))
    chosen = {m: {f: fits["markets"][m][f]["spec_id"] for f in ("L", "S")} for m in MARKETS}
    return {
        "id": "ncaab-inv-ensemble-261127-addendum",
        "date": "2026-11-27",
        "quick_task": "261127-inv-ncaab-line-ensemble",
        "operator_instruction": "investigate NCAAB, and find ways and test accuracy and profitability",
        "not_a_promotion": "research only: nothing served, promoted, wired, or written to src/config/ledger/state",
        "relation": {
            "phase1_rule": fw.PHASE1_RULE_SHA,
            "addendum_1": fw.addendum_sha(),
            "addendum_3": fa.add3_sha(),
            "addendum_4_challenger": ch.add4_sha(),
        },
        "discovery": {
            "data": "phase-1 library joined to <= 2025-26 outcomes via forward.phase1_joined (guarded)",
            "fit": "phase-1 train window (< 2023-12-18); L specs on every train row with an ESPN close, S specs on "
            "train rows with a served mean (totals 2023+)",
            "choice": "per market and family (L = no served input, S = may use the served mean): lowest validation "
            "MAE (2023-12-18 .. 2025-02-09); fall back to L0 (close + train mean residual k) unless the best spec's "
            "date-clustered 95% lower bound of the MAE gain vs L0 is > 0. pmf: normal unless the best of "
            "{t8, empirical, |line|-bucket x early28 normal} beats it on validation (mean Brier at the close +- "
            "{0, 3, 6, 10} points, plus win Brier for spread) with a 95% LB > 0",
            "ideas_tried": disc["ideas_tried"],
            "ideas_log_sha256": lc.canonical_sha256(disc["ideas_log"]),
            "discovery_sha256": fw.sha_file(DISCOVERY_PATH),
            "honest_check": "phase-1 holdout (>= 2025-02-09), already read in phase 1 -> PROVISIONAL",
        },
        "frozen": {
            "frozen_fits_sha256": fw.sha_file(FITS_PATH),
            "chosen": chosen,
            "L0_k": {m: fits["markets"][m]["L0_const"] for m in MARKETS},
            "served_S0_shift": {m: fits["markets"][m]["served_S0_shift"] for m in MARKETS},
            "pmf": {m: {f: fits["markets"][m][f]["dist"]["kind"] for f in ("L", "S")} for m in MARKETS},
            "no_refit_on_2026_27": True,
        },
        "anchors": {
            "accuracy": "ESPN close, stamped at tip (after every served decision): a TIP-TIME forecast; never used "
            "in a bet rule",
            "pnl": "decision-time market-implied centre m: fair P(home/over at the key line) = midpoint of the home "
            "ask and 1 - away ask of the key's own two-sided quote (decision_quotes.jsonl), inverted through the "
            "frozen L pmf. TRANSFER ASSUMPTION: weights fitted with the ESPN close as anchor are applied to m.",
            "espn_open": "not used: no timestamp, absent before season 2024, sign swings observed",
        },
        "cohorts": {
            "window": f"2026-27 Eastern game days <= {LAST_GAME_DAY} (days from 2026-11-27 are addendum-4 W3)",
            "served": "addendum-3 served_event_rows (earliest pre-tip Flat row per (model, event); spread v7 from "
            "2026-11-21 only) with the ESPN close joined by espn_event_id in ledger orientation",
            "espn": "addendum-3 ESPN cohort, rated D1 games with a close",
            "keys": "addendum-1 first-sighting spread/total keys with a two-sided decision quote",
            "inputs_sha256": {
                "served_event_rows": fw.sha_file(fa.SERVED_ROWS),
                "espn_cohort_rows": fw.sha_file(fa.ESPN_ROWS),
                "acc_features_served": fw.sha_file(fa.FEAT_SERVED),
                "acc_features_espn": fw.sha_file(fa.FEAT_ESPN),
                "forward_rows": fw.sha_file(fw.ROWS_PATH),
                "challenger_key_features": fw.sha_file(ch.KEY_FEATS),
                "decision_quotes": fw.sha_file(QUOTES_PATH),
                "espn_lines_2027_ext": fw.sha_file(fw.EXT_LINES),
            },
        },
        "family": {
            "K": K,
            "members": {
                "F1_total_mae_candS_vs_served": "served v6 cohort: |actual - served mu| - |actual - candS| (candS "
                "total = chosen S spec at the close), tip-time",
                "F2_total_mae_candS_vs_served_S0": "same, baseline served mu + frozen S0 shift (the known v6 bias "
                "fix), tip-time",
                "F3_margin_mae_candS_vs_served": "served v7 spread cohort, margin MAE, candS spread at the close",
                "F4_win_brier_candL_vs_served": "served v7m moneyline cohort: home-win Brier, served probability vs "
                "candL spread mean + frozen L pmf at 0",
                "F5_over_brier_candS_vs_served": "served v6 cohort: over Brier at the served row's own line, served "
                "probability vs candS total mean + frozen S pmf",
                "F6_total_mae_pit_centre_vs_served": "decision-time: earliest quoted total key per event, |actual - "
                "served mu| - |actual - (m + k)|, m = market-implied centre",
            },
            "test": "paired (baseline loss - candidate loss), date-clustered bootstrap (4000, seed 17), two-sided; "
            "Holm over K",
            "labels": "INSUFFICIENT-N if n = 0 or < 10 game dates; else IMPROVES-ACCURACY (Holm p < 0.05, point > 0) "
            "/ WORSE (Holm p < 0.05, point < 0) / NO-DIFFERENCE; PROVISIONAL (the <= 11-26 window was read before "
            "for other candidates)",
            "descriptive": "everything else: ESPN cohort (close raw / close + k / best-L ridge / ESPN moneyline close), "
            "served-cohort full tables (MAE, RMSE, bias, Brier, log-loss, hit, calibration), blend B1, PnL",
        },
        "plumbing": "5 seeds, actuals permuted within game date on each forward cohort; each arm's mean error on the "
        "shuffled data is removed (level-neutral: a level offset survives a date-preserving shuffle and is not a "
        "leak); share of testable family members with a plain two-sided 95% CI excluding 0; STOP if > 10%",
        "pnl": {
            "unit": "1U flat per first-sighting key at its ledger ask, net of 0.07 p (1 - p); pushes 0",
            "rules": [
                "served as served (every key)",
                "CONTROL: served probability of the key's selection - ask - fee >= 0",
                "ANCHOR: (m + k) probability - ask - fee >= 0 (the line-anchored rebuild alone)",
                "CANDIDATE: chosen S spec at anchor m, its pmf: probability - ask - fee >= 0",
            ],
            "paired": "CANDIDATE - CONTROL and ANCHOR - CONTROL per key (no bet = 0), date-clustered CI",
            "label": "descriptive only",
        },
        "price_format": "percent or cents only",
        "plumbing_amended": plumbing_amendment(),
    }


def plumbing_amendment() -> dict[str, Any]:
    null = json.loads(NULL_PATH.read_text(encoding="utf-8"))
    base = float(null["pass_share_null_baseline"])
    return {
        "supersedes": "first pin sha 07f6b6d681290c9da6e05b190484162bc6427581b5dbc2b51938b80bcd8ca73f (commit "
        "738d5deb); NO 2026-27 outcome was read under it (no read_log line); amended before the read",
        "why": "the first pinned check (level-neutral plain shuffle, 5 seeds, 4 testable members = 20 tests) was "
        "never run: 3 false passes in 20 trip 10%, and a plain shuffle favours the arm with less within-date spread "
        "(served total v6 7.8 vs close 10.2 points). Outcome-free dry run on synthetic actuals: a midpoint null "
        "without date-centring passed 17-22% per member (the residual keeps the arms' level gap); with centring "
        "7.75-10%, the few-cluster (12-16 dates) bootstrap undercoverage",
        "check": "symmetric null: actual* = midpoint of the two arms' means + (actual - midpoint) centred on its "
        "game-date mean and permuted within game date; 400 seeds; pass = plain two-sided 95% date-clustered CI "
        "excluding 0",
        "stop_members": "F1 (stands for F1 and F2, same games) and F6; F5 (Brier, different pmf scales) reported only",
        "null_baseline_share": base,
        "stop_line": max(0.10, base + STOP_MARGIN),
        "stop_line_rule": "max(10%, the dry-run null pass share + 5 points): the few-cluster bootstrap undercovers",
        "null_dryrun_sha256": fw.sha_file(NULL_PATH),
        "construction_check": "every family arm (means, probabilities) is fingerprinted before the outcome join and "
        "must match after it; STOP otherwise",
        "fail_closed": "a feature spec (RS_a1) on a row without a PIT feature row is NaN (NO_CALL), not imputed",
        "seeds": PLUMB_SEEDS,
    }


def add_sha() -> str:
    return lc.canonical_sha256(json.loads(ADD_PATH.read_text(encoding="utf-8")))


def cmd_pin(_a: argparse.Namespace) -> int:
    ADD_PATH.write_text(
        json.dumps(jsonable(build_addendum()), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    sha = add_sha()
    ADD_STAMP.write_text(f"{sha}  {ADD_PATH.name}\n", encoding="utf-8")
    print(sha)
    return 0


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = add_sha()
    ok = sha == ADD_STAMP.read_text(encoding="utf-8").split()[0]
    print(f"{'OK' if ok else 'MISMATCH'} {sha}")
    return 0 if ok else 1


def _git(args: list[str]) -> bool:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=False).returncode == 0


def guard(git: Callable[[list[str]], bool] | None = _git) -> str:
    sha = add_sha()
    if sha != ADD_STAMP.read_text(encoding="utf-8").split()[0]:
        fw.refuse("addendum sha differs from its stamp")
    add = json.loads(ADD_PATH.read_text(encoding="utf-8"))
    if fw.sha_file(FITS_PATH) != add["frozen"]["frozen_fits_sha256"]:
        fw.refuse("frozen_fits.json differs from the addendum")
    for name, path in (("served_event_rows", fa.SERVED_ROWS), ("espn_cohort_rows", fa.ESPN_ROWS),
                       ("acc_features_served", fa.FEAT_SERVED), ("acc_features_espn", fa.FEAT_ESPN),
                       ("forward_rows", fw.ROWS_PATH), ("challenger_key_features", ch.KEY_FEATS),
                       ("decision_quotes", QUOTES_PATH), ("espn_lines_2027_ext", fw.EXT_LINES)):  # fmt: skip
        if fw.sha_file(path) != add["cohorts"]["inputs_sha256"][name]:
            fw.refuse(f"{name} differs from the addendum")
    if fw.sha_file(NULL_PATH) != add["plumbing_amended"]["null_dryrun_sha256"]:
        fw.refuse("plumbing_null_dryrun.json differs from the addendum")
    if git is not None:
        rels = (
            ADD_REL,
            ADD_STAMP_REL,
            "outputs/ncaab/inv_ensemble_261127/coverage_mde.json",
            "outputs/ncaab/inv_ensemble_261127/plumbing_null_dryrun.json",
            "scripts/ncaab_research/inv_ensemble_261127/ensemble.py",
        )
        for rel in rels:
            if not git(["ls-files", "--error-unmatch", rel]) or not git(
                ["diff", "--quiet", "HEAD", "--", rel]
            ):
                fw.refuse(
                    f"{rel} is not committed clean (pin and coverage must be committed before the read)"
                )
    return sha


def read_logged(sha: str, path: Path | None = None) -> bool:
    p = path or READ_LOG
    if not p.exists():
        return False
    return any(json.loads(x).get("addendum_sha256") == sha for x in p.read_text(encoding="utf-8").splitlines()
               if x.strip())  # fmt: skip


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        fw.refuse("2026-27 outcomes were already read under this addendum sha (one read only)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"addendum_sha256": sha, "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                             "ensemble_py_sha256": fw.sha_file(Path(__file__))}, sort_keys=True) + "\n")  # fmt: skip


# ============================================================================================ coverage (outcome-free)
def holdout_sds(fits: dict, objs: dict, tmpl: dict) -> dict[str, float]:
    """Per-row SD of each member's paired loss difference on the <= 2025-26 phase-1 holdout (prior seasons)."""
    _, j = lib_frame()
    out = {}
    ho_t = market_rows(j, "total", True)
    ho_t = ho_t[ho_t["window"] == "holdout"].reset_index(drop=True)
    act, srv = ho_t["actual_total"].to_numpy(float), ho_t["served_mu_total"].to_numpy(float)
    cs = predict_mu(objs, fits, "total", "S", ho_t, tmpl)
    s0 = fits["markets"]["total"]["served_S0_shift"]
    out["F1_total_mae_candS_vs_served"] = float(np.std(np.abs(act - srv) - np.abs(act - cs)))
    out["F2_total_mae_candS_vs_served_S0"] = float(np.std(np.abs(act - srv - s0) - np.abs(act - cs)))
    out["F6_total_mae_pit_centre_vs_served"] = out["F1_total_mae_candS_vs_served"]  # proxy: close-anchored
    line = ho_t["line_total"].to_numpy(float)
    o = outcome_at(act, line)
    ps = ev.p_above_line(
        srv, ho_t["served_scale_total"].to_numpy(float), line, ho_t["served_dist_total"].to_numpy()
    )
    pc = dist_of(fits, "total", "S").p_above(cs, line, line, ho_t["early28"].to_numpy(float))
    out["F5_over_brier_candS_vs_served"] = float(np.nanstd((ps - o) ** 2 - (pc - o) ** 2))
    ho_s = market_rows(j, "spread", True)
    ho_s = ho_s[ho_s["window"] == "holdout"].reset_index(drop=True)
    act, srv = ho_s["actual_margin"].to_numpy(float), ho_s["served_mu_margin"].to_numpy(float)
    out["F3_margin_mae_candS_vs_served"] = float(
        np.std(np.abs(act - srv) - np.abs(act - predict_mu(objs, fits, "spread", "S", ho_s, tmpl)))
    )
    cl = predict_mu(objs, fits, "spread", "L", ho_s, tmpl)
    ow = outcome_at(act, np.zeros(len(act)))
    pw_s = ev.p_home_from_margin(
        srv, ho_s["served_scale_margin"].to_numpy(float), ho_s["served_dist"].to_numpy()
    )
    pw_c = dist_of(fits, "spread", "L").p_above(cl, np.zeros(len(cl)), ho_s["line_spread_home"].to_numpy(float),
                                                ho_s["early28"].to_numpy(float))  # fmt: skip
    out["F4_win_brier_candL_vs_served"] = float(np.nanstd((pw_s - ow) ** 2 - (pw_c - ow) ** 2))
    return out


def member_rows(srv: pd.DataFrame, keys: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tot = srv[(srv["model_id"] == "ncaab-total-v6") & srv["close_total"].notna()]
    first_tot = pit_total_rows(keys)
    return {
        "F1_total_mae_candS_vs_served": tot,
        "F2_total_mae_candS_vs_served_S0": tot,
        "F3_margin_mae_candS_vs_served": srv[
            (srv["model_id"] == "ncaab-spread-v7") & srv["close_margin"].notna()
        ],
        "F4_win_brier_candL_vs_served": srv[
            (srv["model_id"] == "ncaab-moneyline-v7m") & srv["close_margin"].notna()
        ],
        "F5_over_brier_candS_vs_served": tot,
        "F6_total_mae_pit_centre_vs_served": first_tot,
    }


def pit_total_rows(keys: pd.DataFrame) -> pd.DataFrame:
    """Earliest quoted total key per event (one decision-time row per game)."""
    k = keys[
        (keys["market_type"] == "total") & keys["ask_home_over"].notna() & keys["ask_away_under"].notna()
    ]
    k = k.sort_values(["created_at_utc", "pick_id"])
    return k.drop_duplicates(["espn_event_id"], keep="first").reset_index(drop=True)


def cmd_coverage(_a: argparse.Namespace) -> int:
    fits, objs = load_frozen()
    rule = json.loads((fw.LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    tmpl = b_templates(rule)
    closes = espn_close_by_event()
    srv, esp, keys = served_frame(closes), espn_frame(closes), key_frame(closes)
    sds = holdout_sds(fits, objs, tmpl)
    rows = member_rows(srv, keys)
    out: dict[str, Any] = {"outcome_free": True, "K": K, "window_last_game_day": LAST_GAME_DAY, "members": {}}
    for m in FAMILY:
        d = rows[m]
        days = sorted(set(d["game_day"].tolist()))
        n = len(d)
        out["members"][m] = {
            "n": n, "n_dates": len(days), "first_day": days[0] if days else None, "last_day": days[-1] if days else None,
            "holdout_row_sd": sds[m], "mde_two_sided_holm_k": fa.mde_two(sds[m], n, K),
            "pre_read_status": "INSUFFICIENT-N (< 10 game dates)" if len(days) < N_MIN_DATES else "testable",
        }  # fmt: skip
    out["descriptive_cohorts"] = {
        "espn_rated_games": len(esp), "espn_dates": int(esp["game_day"].nunique()),
        "served_rows_by_model": srv["model_id"].value_counts().to_dict(),
        "served_rows_with_close": srv.groupby("model_id")["close_margin"].apply(lambda s: int(s.notna().sum())).to_dict(),
        "keys_with_two_sided_quote": keys[keys["ask_home_over"].notna() & keys["ask_away_under"].notna()]
        .groupby("market_type").size().to_dict(),
        "served_minus_close_mean_outcome_free": {
            "total_v6": float((srv.loc[srv["model_id"] == "ncaab-total-v6", "mu"]
                               - srv.loc[srv["model_id"] == "ncaab-total-v6", "close_total"]).mean()),
            "spread_v7": float((srv.loc[srv["model_id"] == "ncaab-spread-v7", "mu"]
                                - srv.loc[srv["model_id"] == "ncaab-spread-v7", "close_margin"]).mean()),
        },
    }  # fmt: skip
    write_json(COVERAGE_PATH, out)
    print(json.dumps(out, indent=1, default=str))
    return 0


# ============================================================================================ read
def arm_table(dates: np.ndarray, act: np.ndarray, line: np.ndarray, arms: dict[str, tuple[np.ndarray, np.ndarray]],
              bases: tuple[str, ...]) -> dict[str, Any]:  # fmt: skip
    """Per arm: MAE / RMSE / bias / Brier / log-loss / hit at ``line`` + calibration; paired vs each base."""
    L = {k: fa.per_row(mu, p, act, line) for k, (mu, p) in arms.items()}
    o = outcome_at(act, line)
    out: dict[str, Any] = {}
    for k, (mu, p) in arms.items():
        rec = {**fa.summarize_losses(L[k]), "bias_actual_minus_pred": float(np.nanmean(act - mu)),
               "calibration": fa.calibration_table(p, o), "vs": {}}  # fmt: skip
        for b in bases:
            if b == k or b not in arms:
                continue
            rec["vs"][b] = {
                "d_mae": fa.paired_stat(dates, L[b]["ae"] - L[k]["ae"]),
                "d_brier": fa.paired_stat(dates, L[b]["brier"] - L[k]["brier"]),
                "d_logloss": fa.paired_stat(dates, L[b]["logloss"] - L[k]["logloss"]),
                "d_rmse": fa.rmse_diff(dates, L[b]["se"], L[k]["se"]),
            }
        out[k] = rec
    return out


@dataclass
class Ctx:
    fits: dict
    objs: dict
    tmpl: dict


def served_tables(c: Ctx, srv: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model, market in (("ncaab-total-v6", "total"), ("ncaab-spread-v7", "spread")):
        d = srv[
            (srv["model_id"] == model) & srv[f"close_{'total' if market == 'total' else 'margin'}"].notna()
        ]
        d = d.reset_index(drop=True)
        act = d[actual_col(market)].to_numpy(float)
        line = d["line_home"].to_numpy(float)  # the served row's own (Polymarket) line
        early = d["early28"].to_numpy(float)
        close = d[line_col(market)].to_numpy(float)
        f = c.fits["markets"][market]
        mus = {
            "served": d["mu"].to_numpy(float),
            "served_S0": d["mu"].to_numpy(float) + f["served_S0_shift"],
            "close_raw": close,
            "close_k (L0)": predict_mu(c.objs, c.fits, market, "L0", d, c.tmpl),
            f"candL ({f['L']['spec_id']})": predict_mu(c.objs, c.fits, market, "L", d, c.tmpl),
            f"candS ({f['S']['spec_id']})": predict_mu(c.objs, c.fits, market, "S", d, c.tmpl),
            "B1_blend": predict_mu(c.objs, c.fits, market, "B1", d, c.tmpl),
        }
        dl, ds = dist_of(c.fits, market, "L"), dist_of(c.fits, market, "S")
        arms = {}
        for k, mu in mus.items():
            if k == "served":
                p = d["p_home_or_over_served"].to_numpy(float)
            elif k == "served_S0":
                p = fa.prob_above(mu, d["scale"], line, d["dist"].where(d["dist"].notna(),
                                  "normal" if market == "total" else "t8"))  # fmt: skip
            else:
                p = (ds if k.startswith("candS") or k == "B1_blend" else dl).p_above(mu, line, close, early)
            arms[k] = (mu, p)
        out[model] = {"games": len(d), "dates": int(d["game_day"].nunique()), "line_for_probabilities":
                      "served row's own line", "arms": arm_table(d["game_day"].to_numpy(), act, line, arms,
                                                                 ("served", "served_S0", "close_k (L0)"))}  # fmt: skip
    # moneyline v7m: home-win probability
    d = srv[(srv["model_id"] == "ncaab-moneyline-v7m") & srv["close_margin"].notna()].reset_index(drop=True)
    act = d["actual_margin"].to_numpy(float)
    zero = np.zeros(len(d))
    dl = dist_of(c.fits, "spread", "L")
    close = d["close_margin"].to_numpy(float)
    mu_l0 = predict_mu(c.objs, c.fits, "spread", "L0", d, c.tmpl)
    mu_l = predict_mu(c.objs, c.fits, "spread", "L", d, c.tmpl)
    arms = {"served": (d["mu"].to_numpy(float), d["p_home_or_over_served"].to_numpy(float)),
            "close_k (L0)": (mu_l0, dl.p_above(mu_l0, zero, close, d["early28"].to_numpy(float))),
            "candL": (mu_l, dl.p_above(mu_l, zero, close, d["early28"].to_numpy(float))),
            "espn_ml_close_fair": (np.full(len(d), np.nan), d["ml_close_fair_home"].to_numpy(float))}  # fmt: skip
    out["ncaab-moneyline-v7m"] = {"games": len(d), "dates": int(d["game_day"].nunique()),
                                  "arms": arm_table(d["game_day"].to_numpy(), act, zero, arms,
                                                    ("served", "close_k (L0)"))}  # fmt: skip
    return out


def espn_tables(c: Ctx, esp: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    disc = json.loads(DISCOVERY_PATH.read_text(encoding="utf-8"))
    for market in MARKETS:
        d = esp[esp[line_col(market)].notna()].reset_index(drop=True)
        act = d[actual_col(market)].to_numpy(float)
        close = d[line_col(market)].to_numpy(float)
        early = d["early28"].to_numpy(float)
        dl = dist_of(c.fits, market, "L")
        best_l = disc["markets"][market]["best_L"]
        mus = {"close_raw": close, "close_k (L0)": predict_mu(c.objs, c.fits, market, "L0", d, c.tmpl)}
        if best_l in c.objs[market]:
            mus[f"bestL ({best_l})"] = predict_mu(c.objs, c.fits, market, best_l, d, c.tmpl)
        arms = {k: (mu, dl.p_above(mu, close, close, early)) for k, mu in mus.items()}
        out[market] = {
            "games": len(d),
            "dates": int(d["game_day"].nunique()),
            "arms": arm_table(d["game_day"].to_numpy(), act, close, arms, ("close_k (L0)", "close_raw")),
        }
        if market == "spread":
            zero = np.zeros(len(d))
            warms = {k: (mu, dl.p_above(mu, zero, close, early)) for k, mu in mus.items()}
            warms["espn_ml_close_fair"] = (np.full(len(d), np.nan), d["ml_close_fair_home"].to_numpy(float))
            out["win"] = {"games": len(d), "arms": arm_table(d["game_day"].to_numpy(), act, zero, warms,
                                                             ("close_k (L0)", "espn_ml_close_fair"))}  # fmt: skip
    return out


def pnl_tables(c: Ctx, keys: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for market in MARKETS:
        d = keys[(keys["market_type"] == market) & keys["ask_home_over"].notna()
                 & keys["ask_away_under"].notna()].reset_index(drop=True)  # fmt: skip
        act = d[actual_col(market)].to_numpy(float)
        L = d["line_home"].to_numpy(float)
        early = d["early28"].to_numpy(float)
        dl, ds = dist_of(c.fits, market, "L"), dist_of(c.fits, market, "S")
        fair = market_fair_home(d["ask_home_over"].to_numpy(float), d["ask_away_under"].to_numpy(float))
        m = implied_centre(fair, L, dl, early)
        mu_anchor = predict_mu(c.objs, c.fits, market, "L0", d, c.tmpl, anchor=m)
        mu_cand = predict_mu(c.objs, c.fits, market, "S", d, c.tmpl, anchor=m)
        sel = d["selection"].str.lower().to_numpy()
        home = np.isin(sel, ["home", "over"])
        side = np.where(home, 1.0, -1.0)
        ask = d["ask"].astype(float).to_numpy()
        allin = ask + fp.fee(ask)

        def psel(ph: np.ndarray, home: np.ndarray = home) -> np.ndarray:
            return np.where(home, ph, 1.0 - ph)

        p_srv = psel(d["p_home_or_over_served"].to_numpy(float))
        p_anc = psel(dl.p_above(mu_anchor, L, m, early))
        p_cand = psel(ds.p_above(mu_cand, L, m, early))
        sides = {
            "served_as_served": side,
            "control_served_prob_rule": np.where(p_srv - allin >= 0, side, 0.0),
            "anchor_rule (m + k)": np.where(p_anc - allin >= 0, side, 0.0),
            f"candidate_rule ({c.fits['markets'][market]['S']['spec_id']} at m)": np.where(p_cand - allin >= 0, side, 0.0),
        }  # fmt: skip
        rec: dict[str, Any] = {"keys": len(d), "dates": int(d["game_day"].nunique()),
                               "mean_abs_centre_minus_close": float(np.nanmean(np.abs(m - d[f"close_{'margin' if market == 'spread' else 'total'}"]))),
                               "mean_p_minus_ask": {"served": float(np.nanmean(p_srv - ask)),
                                                    "anchor": float(np.nanmean(p_anc - ask)),
                                                    "candidate": float(np.nanmean(p_cand - ask))}}  # fmt: skip
        rec["rules"] = {k: fp.block(d, s, ask, act) for k, s in sides.items()}
        dates = d["game_day"].to_numpy()
        ok = ~np.isnan(act)

        def pnl(s: np.ndarray, act: np.ndarray = act, L: np.ndarray = L, ask: np.ndarray = ask) -> np.ndarray:
            return fp.bet_pnl(fp.side_won(s, act, L), np.where(s != 0, ask, np.nan))

        ctrl = sides["control_served_prob_rule"]
        for k in list(sides)[2:]:
            diff = pnl(sides[k]) - pnl(ctrl)
            rec[f"{k}_minus_control"] = {
                **fa.paired_stat(dates[ok], diff[ok]),
                "units": float(diff[ok].sum()),
            }
        out[market] = rec
    return out


@dataclass
class Arms:
    """One family member's frozen arms (computed before any outcome is joined)."""

    kind: str  # mae | brier
    market: str
    dates: np.ndarray
    line: np.ndarray  # outcome line for Brier members (served line or 0)
    base_mu: np.ndarray
    cand_mu: np.ndarray
    base_p: np.ndarray | None = None
    cand_p: np.ndarray | None = None

    def loss_diff(self, act: np.ndarray) -> np.ndarray:
        """baseline loss - candidate loss (> 0 = candidate more accurate)."""
        if self.kind == "mae":
            return np.abs(act - self.base_mu) - np.abs(act - self.cand_mu)
        o = outcome_at(act, self.line)
        return (self.base_p - o) ** 2 - (self.cand_p - o) ** 2

    def fingerprint(self) -> str:
        parts = [self.base_mu, self.cand_mu] + [x for x in (self.base_p, self.cand_p) if x is not None]
        return lc.canonical_sha256([np.round(np.nan_to_num(x, nan=-9999.0), 9).tolist() for x in parts])


def member_arms(c: Ctx, srv: pd.DataFrame, keys: pd.DataFrame) -> dict[str, Arms]:
    rows = member_rows(srv, keys)
    out: dict[str, Arms] = {}
    for mname in FAMILY:
        d = rows[mname].reset_index(drop=True)
        market = "spread" if mname.startswith(("F3", "F4")) else "total"
        f = c.fits["markets"][market]
        dates = d["game_day"].to_numpy()
        srv_mu = d["mu"].to_numpy(float)
        if mname.startswith(("F1", "F2", "F3")):
            base = srv_mu + (f["served_S0_shift"] if mname.startswith("F2") else 0.0)
            cand = predict_mu(c.objs, c.fits, market, "S", d, c.tmpl)
            out[mname] = Arms("mae", market, dates, np.zeros(len(d)), base, cand)
        elif mname.startswith("F6"):
            L = d["line_home"].to_numpy(float)
            fair = market_fair_home(d["ask_home_over"].to_numpy(float), d["ask_away_under"].to_numpy(float))
            centre = implied_centre(fair, L, dist_of(c.fits, market, "L"), d["early28"].to_numpy(float))
            cand = predict_mu(c.objs, c.fits, market, "L0", d, c.tmpl, anchor=centre)
            out[mname] = Arms("mae", market, dates, np.zeros(len(d)), srv_mu, cand)
        elif mname.startswith("F4"):
            zero = np.zeros(len(d))
            mu = predict_mu(c.objs, c.fits, "spread", "L", d, c.tmpl)
            pc = dist_of(c.fits, "spread", "L").p_above(
                mu, zero, d["close_margin"].to_numpy(float), d["early28"].to_numpy(float)
            )
            ps = d["p_home_or_over_served"].to_numpy(float)
            out[mname] = Arms("brier", market, dates, zero, srv_mu, mu, ps, pc)
        else:  # F5 over Brier at the served line
            L = d["line_home"].to_numpy(float)
            mu = predict_mu(c.objs, c.fits, "total", "S", d, c.tmpl)
            pc = dist_of(c.fits, "total", "S").p_above(
                mu, L, d["close_total"].to_numpy(float), d["early28"].to_numpy(float)
            )
            ps = d["p_home_or_over_served"].to_numpy(float)
            out[mname] = Arms("brier", market, dates, L, srv_mu, mu, ps, pc)
    return out


def member_actuals(srv: pd.DataFrame, keys: pd.DataFrame) -> dict[str, np.ndarray]:
    rows = member_rows(srv, keys)
    out = {}
    for m in FAMILY:
        market = "spread" if m.startswith(("F3", "F4")) else "total"
        out[m] = rows[m][actual_col(market)].to_numpy(float)
    return out


def family_tests(arms: dict[str, Arms], acts: dict[str, np.ndarray]) -> dict[str, Any]:
    """The pinned K members: paired date-clustered test, Holm over K, verdict labels."""
    res: dict[str, Any] = {}
    for mname in FAMILY:
        a = arms[mname]
        diff = a.loss_diff(acts[mname])
        s = fa.paired_stat(a.dates, diff)
        res[mname] = {
            "n": int((~np.isnan(diff)).sum()),
            "n_dates": s["n_dates"],
            "point": s["point"],
            "ci95": s["ci95"],
            "p_two_sided": s["p_two_sided"],
        }
    testable = [m for m in FAMILY if res[m]["n"] > 0 and res[m]["n_dates"] >= N_MIN_DATES]
    holm = ev.holm([res[m]["p_two_sided"] for m in FAMILY], K)
    for m, hp in zip(FAMILY, holm, strict=True):
        r = res[m]
        r["holm_p"] = hp
        if m not in testable:
            r["verdict"] = "INSUFFICIENT-N"
        elif hp < 0.05:
            r["verdict"] = "IMPROVES-ACCURACY" if r["point"] > 0 else "WORSE"
        else:
            r["verdict"] = "NO-DIFFERENCE"
        r["label"] = "PROVISIONAL"
    return res


def shuffled(act: np.ndarray, dates: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = act.copy()
    for day in np.unique(dates):
        idx = np.flatnonzero((dates == day) & ~np.isnan(act))
        out[idx] = act[rng.permutation(idx)]
    return out


def plumbing(
    arms: dict[str, Arms], acts: dict[str, np.ndarray], seeds: int = PLUMB_SEEDS, stop_line: float = 0.10
) -> dict[str, Any]:
    """Symmetric-null shuffled-outcome check. actual* = midpoint of the two arms' means + the real residual from
    that midpoint, centred on its game-date mean and permuted within game date: the two arms are equidistant from
    the null outcome level, so a correct pipeline passes ~5% per MAE member (a raw residual keeps the arms' level
    gap, which a date-preserving shuffle cannot remove: measured 17-22% on synthetic actuals before the read).
    Stop rule: mean pass share over the testable MAE members, F1 and F2 counted once (F1 stands for both)."""
    per: dict[str, dict[str, Any]] = {}
    for mname in FAMILY:
        a = arms[mname]
        mid = 0.5 * (a.base_mu + a.cand_mu)
        resid = acts[mname] - mid
        dm = pd.Series(resid).groupby(a.dates).transform("mean").to_numpy()
        resid = resid - dm
        ok = ~np.isnan(resid) & ~np.isnan(mid)
        if len(set(a.dates[ok].tolist())) < N_MIN_DATES:
            per[mname] = {"testable": False}
            continue
        hits = 0
        for seed in range(1, seeds + 1):
            act_s = mid + shuffled(resid, a.dates, seed)
            s = fa.paired_stat(a.dates, a.loss_diff(act_s))
            hits += int(s["ci95"][0] is not None and (s["ci95"][0] > 0 or s["ci95"][1] < 0))
        per[mname] = {"testable": True, "seeds": seeds, "passes": hits, "share": hits / seeds}
    stop_members = [
        m
        for m in ("F1_total_mae_candS_vs_served", "F6_total_mae_pit_centre_vs_served")
        if per[m].get("testable")
    ]
    share = float(np.mean([per[m]["share"] for m in stop_members])) if stop_members else 0.0
    return {
        "per_member": per,
        "stop_members": stop_members,
        "stop_share": share,
        "stop_line": stop_line,
        "verdict": "LEAK_SUSPECT" if share > stop_line else "NO_LEAK",
    }


def dispersion(arms: dict[str, Arms]) -> dict[str, Any]:
    """Outcome-free: within-date SD of each arm's mean (a less dispersed forecaster wins a plain shuffle)."""
    out = {}
    for m, a in arms.items():
        df = pd.DataFrame({"d": a.dates, "b": a.base_mu, "c": a.cand_mu})
        out[m] = {
            "within_date_sd_base": float(df.groupby("d")["b"].std().mean()),
            "within_date_sd_cand": float(df.groupby("d")["c"].std().mean()),
            "cand_nan": int(np.isnan(a.cand_mu).sum()),
            "n": len(df),
        }
    return out


def synthetic_actuals(srv: pd.DataFrame, esp: pd.DataFrame, keys: pd.DataFrame, seed: int) -> tuple:
    """DRY RUN only: close (else served mean) + pmf-scale noise. No outcome is read."""
    rng = np.random.default_rng(seed)
    out = []
    for d in (srv, esp, keys):
        d = d.copy()
        cm = d["close_margin"].to_numpy(float)
        ct = d["close_total"].to_numpy(float)
        mu = d["mu"].to_numpy(float) if "mu" in d else np.full(len(d), np.nan)
        is_tot = (d["market_type"] == "total").to_numpy() if "market_type" in d else np.zeros(len(d), bool)
        cm = np.where(np.isnan(cm), np.where(is_tot, 0.0, mu), cm)
        ct = np.where(np.isnan(ct), np.where(is_tot, mu, 140.0), ct)
        d["actual_margin"] = np.round(cm + rng.normal(0, 11.1, len(d)))
        d["actual_total"] = np.round(ct + rng.normal(0, 16.7, len(d)))
        out.append(d)
    return tuple(out)


def run_all(
    c: Ctx,
    srv: pd.DataFrame,
    esp: pd.DataFrame,
    keys: pd.DataFrame,
    arms0: dict[str, Arms],
    seeds: int = PLUMB_SEEDS,
    stop_line: float = 0.10,
) -> dict[str, Any]:
    arms = member_arms(c, srv, keys)
    if any(arms[m].fingerprint() != arms0[m].fingerprint() for m in FAMILY):
        fw.refuse("a family arm changed when outcomes were joined (construction check)")
    acts = member_actuals(srv, keys)
    pl = plumbing(arms, acts, seeds, stop_line)
    res: dict[str, Any] = {
        "plumbing": pl,
        "dispersion": dispersion(arms),
        "construction_check": "PASS: arms identical before and after the outcome join",
    }
    if pl["verdict"] != "NO_LEAK":
        res["stopped"] = "plumbing LEAK_SUSPECT"
        return res
    res["family"] = family_tests(arms, acts)
    res["served_cohorts"] = served_tables(c, srv)
    res["espn_cohort"] = espn_tables(c, esp)
    res["pnl"] = pnl_tables(c, keys)
    return res


def frames_and_ctx() -> tuple[Ctx, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fits, objs = load_frozen()
    rule = json.loads((fw.LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    c = Ctx(fits, objs, b_templates(rule))
    closes = espn_close_by_event()
    return c, served_frame(closes), espn_frame(closes), key_frame(closes)


def cmd_dry_run(a: argparse.Namespace) -> int:
    """Exercise every post-join code path on SYNTHETIC actuals; no read log, no outcome join."""
    c, srv0, esp0, keys0 = frames_and_ctx()
    arms0 = member_arms(c, srv0, keys0)
    srv, esp, keys = synthetic_actuals(srv0, esp0, keys0, 7)
    res = run_all(c, srv, esp, keys, arms0, a.seeds, stop_line=1.0)  # no stop: this measures the null
    write_json(Path(a.out), {"DRY_RUN_SYNTHETIC_ACTUALS": True, **res})
    write_json(
        NULL_PATH,
        {
            "DRY_RUN_SYNTHETIC_ACTUALS": True,
            "synthetic": "close (else served mean) + N(0, 11.1) margin / N(0, 16.7) total, rounded; seed 7",
            "plumbing_null": res["plumbing"],
            "dispersion_outcome_free": res["dispersion"],
            "arm_fingerprints": {m: arms0[m].fingerprint() for m in FAMILY},
            "pass_share_null_baseline": res["plumbing"]["stop_share"],
        },
    )
    brief = {"plumbing": res["plumbing"], "dispersion": res["dispersion"], "family": res.get("family")}
    print(json.dumps(jsonable(brief), indent=1, default=str))
    return 0


def cmd_read(a: argparse.Namespace) -> int:
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 target-game outcomes (line-ensemble read)")
    sha = guard()
    c, srv0, esp0, keys0 = frames_and_ctx()
    arms0 = member_arms(c, srv0, keys0)  # every family arm frozen before the join
    append_read_line(sha)  # the one read is logged BEFORE any outcome is joined
    finals = fw.index_final_scores()
    srv, st_s = fw.join_outcomes(srv0, finals, True)
    esp, st_e = fw.join_outcomes(esp0, finals, True)
    keys, st_k = fw.join_outcomes(keys0, finals, True)
    add = json.loads(ADD_PATH.read_text(encoding="utf-8"))
    res = run_all(c, srv, esp, keys, arms0, PLUMB_SEEDS, float(add["plumbing_amended"]["stop_line"]))
    res = {
        "addendum_sha256": sha,
        "window_last_game_day": LAST_GAME_DAY,
        "join_stats": {"served": dict(st_s), "espn": dict(st_e), "keys": dict(st_k)},
        **res,
    }
    write_json(PLUMBING_PATH, {"addendum_sha256": sha, **res["plumbing"]})
    write_json(RESULT_PATH, res)
    if "stopped" in res:
        print("STOP: plumbing LEAK_SUSPECT")
        return 3
    print(json.dumps(jsonable(res["family"]), indent=1))
    return 0


# ============================================================================================ main
STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "discover": cmd_discover,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "coverage": cmd_coverage,
    "dry-run": cmd_dry_run,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--allow-2027-outcomes", action="store_true")
    p.add_argument("--seeds", type=int, default=PLUMB_SEEDS)
    p.add_argument("--out", default="dry_run_result.json")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
