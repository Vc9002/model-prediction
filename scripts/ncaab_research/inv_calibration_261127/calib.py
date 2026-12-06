"""NCAAB investigation: probability calibration, uncertainty and bet selection (quick 261127-inv-ncaab-calibration-selection).

Research only: nothing served, promoted or wired. No src/, config, calibrator, ledger or state write; the runtime
ledger is opened read-only (mode=ro) through the forward modules, which are imported unchanged.

Question: the served cover / over / home-win probabilities are a t8 or normal CDF of the served mean around the line
at a fixed scale, and phase 1 found them overconfident against the ESPN close. Can a calibrated probability (a
line-anchored blend, a heteroscedastic SD model, Platt / beta / isotonic / shrink) be more accurate, and does it change
which bets clear the fee?

Stages (OPENBLAS_NUM_THREADS=1, n_jobs 1):
    discover            prior seasons only (phase-1 library <= 2025-26): fit every idea on TRAIN, choose on
                        VALIDATION, report the phase-1 HOLDOUT as PROVISIONAL, freeze the chosen spec on all
                        <= 2025-26 rows; prior-season selection / staking tables at a consensus-price proxy
    cohort              outcome-free 2026-27 cohort extract (served games + first-sighting keys), PIT spread line
                        for moneyline rows, frozen-calibrator probabilities, pinned-rule bet counts
    coverage            outcome-free coverage + MDE report
    pin / verify-pin    addendum-5 (this investigation) + sha256 stamp
    read --allow-2027-outcomes   ONE logged read of settled 2026-27 games
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
FWD = HERE.parent / "forward_261127"
if str(FWD) not in sys.path:
    sys.path.insert(0, str(FWD))

import forward as fw
import forward_accuracy as fa
import forward_pnl as fp

ev, lc = fw.ev, fw.lc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaab" / "inv_calibration_261127"
DISCOVERY = OUT / "discovery.json"
ARTIFACTS = OUT / "frozen_calibrators.json"
COHORT = OUT / "cohort_2027.jsonl"
COHORT_MANIFEST = OUT / "cohort_manifest.json"
COVERAGE = OUT / "coverage_mde.json"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "result_2027.json"
ADD_PATH = HERE / "addendum_inv_calibration_261127.json"
ADD_STAMP = HERE / "addendum_inv_calibration_261127.sha256"
ADD_REL = "scripts/ncaab_research/inv_calibration_261127/addendum_inv_calibration_261127.json"
ADD_STAMP_REL = "scripts/ncaab_research/inv_calibration_261127/addendum_inv_calibration_261127.sha256"
CHALLENGER_ADD4_SHA = "f0d010e6b1705396ae9665da17b6caa22009fc12531a0be116a610e89de2b72b"

MARKETS = ("spread", "total", "moneyline")
MODEL_OF = {"spread": "ncaab-spread-v7", "total": "ncaab-total-v6", "moneyline": "ncaab-moneyline-v7m"}
K_FAMILY = 3  # cover Brier (spread), over Brier (total), home-win Brier (moneyline): served vs calibrated
N_MIN_DATES = 10
PROXY_ASKS = (
    0.50,
    0.51,
    0.524,
)  # consensus-close proxy ask per side at the ESPN close (51c = phase-1 median ask)
PROXY_MAIN = 0.51
ML_PROXY_OVERROUND = (
    0.01  # per side, on the spread-implied fair home probability (no historical ML price held)
)
EDGE_BAND = (0.05, 0.12)
T_GRID = (0.0, 0.01, 0.02, 0.03, 0.05)
CAP_GRID = (None, 0.85, 0.75, 0.65)
ML_PRICE_BUCKETS = (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
MIN_RULE_BETS = 100
ML_LINE_COVERAGE_MIN = 0.80
PLUMB_SEEDS = (1, 2, 3, 4, 5)
LEAK_SHARE = 0.10
OPENER_2027 = fw.SEASON_2027_FIRST_DAY
TRIM_MADS = (
    6.0  # Gaussian fits drop |y - median| > 6 x 1.4826 MAD (data errors such as a -138.6 total residual)
)
EPS = 1e-6


# ============================================================================================ frames
def _cov(d: pd.DataFrame, market: str) -> np.ndarray:
    """Variance covariates buildable for both history and 2026-27 rows (no conference ids in 2026-27 rows)."""
    L = d["L"].to_numpy(float)
    size = np.abs(L) / 10.0 if market != "total" else (L - 143.0) / 10.0
    early = d["early"].to_numpy(float)
    neu = d["neutral"].to_numpy(float)
    ldso = np.log1p(np.clip(d["dso"].to_numpy(float), 0, None)) - 4.0
    return np.column_stack([np.ones(len(d)), size, early, neu, ldso])


def history_frame(joined: pd.DataFrame, market: str) -> pd.DataFrame:
    """Prior-season rows (phase-1 library, <= 2025-26) in one common layout."""
    j = joined
    if market == "total":
        j = j[j["served_mu_total"].notna() & j["line_total"].notna()]
        mu, L = j["served_mu_total"], j["line_total"]
        actual = mu + j["y_a_total"]
        pb, _, _ = ev.served_prob(j, "total", np.zeros(len(j)))
    else:
        j = j[j["served_mu_margin"].notna() & j["line_spread_home"].notna()]
        mu, L = j["served_mu_margin"], j["line_spread_home"]
        actual = mu + j["y_a_spread"]
        pb, _, _ = ev.served_prob(j, market, np.zeros(len(j)))
    d = pd.DataFrame(
        {
            "event_id": j["event_id"].to_numpy(),
            "date": j["game_date"].to_numpy(),
            "season": j["season"].to_numpy(),
            "window": j["window"].to_numpy(),
            "mu": mu.to_numpy(float),
            "L": L.to_numpy(float),
            "actual": actual.to_numpy(float),
            "p_served": pb,
            "early": j["early28"].astype(float).to_numpy(),
            "neutral": j["neutral"].astype(float).to_numpy(),
            "dso": j["days_since_opener"].to_numpy(float),
            "tier_pair": j["tier_pair"].to_numpy(),
        }
    )
    d = d[d["actual"].notna()].reset_index(drop=True)
    d["o"] = outcome(d, market)
    return d


def outcome(d: pd.DataFrame, market: str) -> np.ndarray:
    a = d["actual"].to_numpy(float)
    ref = np.zeros(len(d)) if market == "moneyline" else d["L"].to_numpy(float)
    return np.where(np.isnan(a), np.nan, np.where(a > ref, 1.0, np.where(a < ref, 0.0, np.nan)))


def at_line(market: str, d: pd.DataFrame) -> np.ndarray:
    """The threshold the probability is about: the row's line (cover / over) or 0 (home win)."""
    return np.zeros(len(d)) if market == "moneyline" else d["L"].to_numpy(float)


# ============================================================================================ calibrators
@dataclass
class Spec:
    sid: str
    market: str
    kind: str  # beta | platt | isotonic | shrink | gauss | logit_mu | logit_mu_line
    desc: str
    line: bool = (
        False  # needs the market line (all spread/total specs have one; moneyline: a PIT spread line)
    )
    intercept: bool = True
    hetero: bool = False
    w_early: bool = False
    tdist: bool = False
    served_mean: bool = False  # mean = served mu (w fixed at 1, no line anchoring)
    tier: bool = False  # conference tier in the variance (not buildable for 2026-27: descriptive only)
    mu_only: bool = False  # moneyline gauss on mu without the line


def spec_list(market: str) -> list[Spec]:
    if market in ("spread", "total"):
        lab = "|line|" if market == "spread" else "total line level"
        return [
            Spec("C1_beta", market, "beta", "beta calibration of served p (phase-1 V10 form, refit)", True),
            Spec("C2_platt", market, "platt", "Platt: logistic on logit(served p)", True),
            Spec("C3_isotonic", market, "isotonic", "isotonic on served p", True),
            Spec("C4_shrink", market, "shrink", "linear shrink of served p toward 50%", True),
            Spec(
                "C5a_line_noint",
                market,
                "gauss",
                "line-anchored N(L + w(mu-L), s), no intercept",
                True,
                intercept=False,
            ),
            Spec("C5b_line", market, "gauss", "line-anchored N(L + c + w(mu-L), s)", True),
            Spec(
                "C6_line_hetero",
                market,
                "gauss",
                f"C5b with log-SD on {lab}, early28, neutral, log days",
                True,
                hetero=True,
            ),
            Spec(
                "C6t_line_hetero_tier",
                market,
                "gauss",
                "C6 + conference tier pair in the SD (not buildable for 2026-27 rows: descriptive)",
                True,
                hetero=True,
                tier=True,
            ),
            Spec(
                "C7_served_hetero",
                market,
                "gauss",
                "served mean, heteroscedastic SD (C6 covariates)",
                True,
                hetero=True,
                served_mean=True,
                intercept=False,
            ),
            Spec("C8_line_t8", market, "gauss", "C5b with a t8 error", True, tdist=True),
            Spec(
                "C9_line_hetero_wearly",
                market,
                "gauss",
                "C6 + w x early28 interaction",
                True,
                hetero=True,
                w_early=True,
            ),
        ]
    return [
        Spec("M1_platt_mu", market, "logit_mu", "logistic on served mu (expected margin)"),
        Spec("M2_gauss_mu", market, "gauss", "margin ~ N(c + w mu, s): P(margin > 0)", mu_only=True),
        Spec("M3_beta", market, "beta", "beta calibration of served p"),
        Spec("M4_isotonic", market, "isotonic", "isotonic on served p"),
        Spec("M4s_shrink", market, "shrink", "linear shrink of served p toward 50%"),
        Spec("M5_line", market, "gauss", "spread-line blend: margin ~ N(L + c + w(mu-L), s)", True),
        Spec(
            "M6_line_hetero",
            market,
            "gauss",
            "M5 with heteroscedastic SD (|line|, early28, neutral, log days)",
            True,
            hetero=True,
        ),
        Spec("M7_logit_mu_line", market, "logit_mu_line", "logistic on (served mu, spread line)", True),
    ]


def _trim(y: np.ndarray) -> np.ndarray:
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med))
    return np.abs(y - med) <= TRIM_MADS * mad


def _tier_cols(d: pd.DataFrame) -> np.ndarray:
    t = d["tier_pair"].astype(str).to_numpy()
    levels = ("HH", "HL")  # reference LL
    return np.column_stack([(t == lv).astype(float) for lv in levels])


def _design(spec: Spec, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(y, mean design X, sd design Z). y is relative to the anchor (L for line specs, 0 otherwise)."""
    mu, a = d["mu"].to_numpy(float), d["actual"].to_numpy(float)
    if spec.served_mean:
        y, X = a - mu, np.zeros((len(d), 0))
    elif spec.mu_only:
        y, X = a, mu[:, None]
    else:
        L = d["L"].to_numpy(float)
        x = mu - L
        y = a - L
        X = x[:, None] if not spec.w_early else np.column_stack([x, x * d["early"].to_numpy(float)])
    if spec.intercept:
        X = np.column_stack([np.ones(len(d)), X])
    if spec.hetero:
        Z = _cov(d, spec.market)
        if spec.tier:
            Z = np.column_stack([Z, _tier_cols(d)])
    else:
        Z = np.ones((len(d), 1))
    return y, X, Z


def _nll(theta: np.ndarray, y: np.ndarray, X: np.ndarray, Z: np.ndarray, tdist: bool) -> float:
    kx = X.shape[1]
    m = X @ theta[:kx] if kx else np.zeros(len(y))
    s = np.exp(np.clip(Z @ theta[kx:], -5, 5))
    r = (y - m) / s
    if tdist:
        return float(-(stats.t.logpdf(r, 8) - np.log(s)).sum())
    return float((np.log(s) + 0.5 * r * r).sum())


def fit_spec(spec: Spec, d: pd.DataFrame) -> dict[str, Any]:
    """Fit one calibrator on rows ``d`` (outcomes <= 2025-26 only)."""
    ok = ~np.isnan(d["actual"].to_numpy(float))
    d = d.loc[ok]
    o = d["o"].to_numpy(float)
    has_o = ~np.isnan(o)
    p = d["p_served"].to_numpy(float)
    if spec.kind == "beta":
        b = fw.fit_beta(p[has_o], o[has_o])
        return {"a": b.a, "b": b.b, "c": b.c}
    if spec.kind == "platt":
        from sklearn.linear_model import LogisticRegression

        q = np.clip(p[has_o], EPS, 1 - EPS)
        lr = LogisticRegression(penalty=None, max_iter=1000).fit(
            np.log(q / (1 - q))[:, None], o[has_o].astype(int)
        )
        return {"coef": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}
    if spec.kind == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p[has_o], o[has_o])
        return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    if spec.kind == "shrink":
        u = p[has_o] - 0.5
        return {"lam": float((u * (o[has_o] - 0.5)).sum() / (u * u).sum())}
    if spec.kind in ("logit_mu", "logit_mu_line"):
        from sklearn.linear_model import LogisticRegression

        x = _logit_x(spec, d)
        lr = LogisticRegression(penalty=None, max_iter=1000).fit(x[has_o], o[has_o].astype(int))
        return {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    y, X, Z = _design(spec, d)
    keep = _trim(y)
    y, X, Z = y[keep], X[keep], Z[keep]
    kx = X.shape[1]
    beta0 = np.linalg.lstsq(X, y, rcond=None)[0] if kx else np.zeros(0)
    res = y - (X @ beta0 if kx else 0.0)
    g0 = np.zeros(Z.shape[1])
    g0[0] = math.log(res.std() * (math.sqrt(6 / 8) if spec.tdist else 1.0))
    theta0 = np.concatenate([beta0, g0])
    r = optimize.minimize(_nll, theta0, args=(y, X, Z, spec.tdist), method="L-BFGS-B")
    return {
        "theta": r.x.tolist(),
        "kx": kx,
        "converged": bool(r.success),
        "n_fit": len(y),
        "n_trimmed": int((~keep).sum()),
    }


def _logit_x(spec: Spec, d: pd.DataFrame) -> np.ndarray:
    mu = d["mu"].to_numpy(float) / 10.0
    if spec.kind == "logit_mu":
        return mu[:, None]
    return np.column_stack([mu, d["L"].to_numpy(float) / 10.0])


def predict_spec(spec: Spec, fit: dict[str, Any], d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """(P(home cover / over / home win), point prediction or None). NaN where an input is missing."""
    p = d["p_served"].to_numpy(float) if "p_served" in d else np.full(len(d), np.nan)
    if spec.kind == "beta":
        return fw.Beta(fit["a"], fit["b"], fit["c"])(p), None
    if spec.kind == "platt":
        q = np.clip(p, EPS, 1 - EPS)
        return 1 / (1 + np.exp(-(fit["coef"] * np.log(q / (1 - q)) + fit["intercept"]))), None
    if spec.kind == "isotonic":
        return np.interp(p, fit["x"], fit["y"]), None
    if spec.kind == "shrink":
        return 0.5 + fit["lam"] * (p - 0.5), None
    if spec.kind in ("logit_mu", "logit_mu_line"):
        z = _logit_x(spec, d) @ np.asarray(fit["coef"]) + fit["intercept"]
        return 1 / (1 + np.exp(-z)), None
    d2 = d.assign(actual=np.zeros(len(d)))
    _, X, Z = _design(spec, d2)
    th, kx = np.asarray(fit["theta"]), fit["kx"]
    m = X @ th[:kx] if kx else np.zeros(len(d))
    s = np.exp(np.clip(Z @ th[kx:], -5, 5))
    if spec.served_mean:
        point = d["mu"].to_numpy(float) + m
    elif spec.mu_only:
        point = m
    else:
        point = d["L"].to_numpy(float) + m
    dist = np.full(len(d), "t8" if spec.tdist else "normal")
    return ev.p_above_line(point, s, at_line(spec.market, d), dist), point


# ============================================================================================ scoring helpers
def brier(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    return (p - o) ** 2


def logloss(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    q = np.clip(p, EPS, 1 - EPS)
    return -(o * np.log(q) + (1 - o) * np.log(1 - q))


def clustered(dates: np.ndarray, diff: np.ndarray) -> dict[str, Any]:
    """Date-clustered mean with 95% CI and two-sided p (4000 resamples, seed 17)."""
    return fa.paired_stat(np.asarray(dates), np.asarray(diff, float))


def side_pnl(won: np.ndarray, ask: np.ndarray) -> np.ndarray:
    price = ask + fp.fee(ask)
    return np.where(won == 1.0, 1.0 / price - 1.0, np.where(won == 0.0, -1.0, 0.0))


def stakes(p_side: np.ndarray, ask: np.ndarray) -> dict[str, np.ndarray]:
    """Flat 1U; edge-scaled 1.0-2.0U (src ledger._edge_sized_units: 1 + min(1, edge/0.08) when edge > 1%);
    quarter-Kelly at 1U = 1% of bankroll, capped at 2U (0 when the Kelly fraction is <= 0)."""
    edge = p_side - ask
    price = ask + fp.fee(ask)
    kelly = (p_side - price) / (1 - price)
    return {
        "flat": np.ones(len(ask)),
        "edge_scaled": np.where(edge > 0.01, 1 + np.minimum(1, edge / 0.08), 1.0),
        "quarter_kelly": np.clip(0.25 * kelly * 100, 0, 2.0),
    }


def rule_block(
    dates: np.ndarray,
    bet: np.ndarray,
    won: np.ndarray,
    ask: np.ndarray,
    p_side: np.ndarray,
    with_ci: bool = True,
) -> dict[str, Any]:
    g = bet & ~np.isnan(won)
    out: dict[str, Any] = {"bets": int(bet.sum()), "graded": int(g.sum())}
    if not g.any():
        return out
    pnl = side_pnl(won[g], ask[g])
    out.update(
        wins=int((won[g] == 1).sum()),
        losses=int((won[g] == 0).sum()),
        units_net=float(pnl.sum()),
        hit_pct=100 * float((won[g] == 1).mean()),
        roi_net_pct=100 * float(pnl.mean()),
        mean_ask_cents=100 * float(ask[g].mean()),
        n_dates=len(set(dates[g].tolist())),
    )
    if with_ci:
        s = clustered(dates[g], pnl)
        out["roi_net_ci95_pct"] = [None if v is None else 100 * v for v in s["ci95"]]
        q = float(np.mean(ask[g] + fp.fee(ask[g])))
        out["roi_mde_pct"] = 100 * (1.96 + 0.8416) * math.sqrt((1 - q) / q) / math.sqrt(g.sum())
    for name, st in stakes(p_side[g], ask[g]).items():
        staked = float(st.sum())
        out[f"sizing_{name}"] = {
            "staked_units": staked,
            "units_net": float((st * pnl).sum()),
            "roi_per_staked_pct": 100 * float((st * pnl).sum()) / staked if staked else None,
        }
    return out


# ============================================================================================ discovery
def evaluate_specs(market: str, H: pd.DataFrame) -> dict[str, Any]:
    tr, va, ho = (H[H["window"] == w].reset_index(drop=True) for w in ("train", "validation", "holdout"))
    out: dict[str, Any] = {"n": {"train": len(tr), "validation": len(va), "holdout": len(ho)}, "specs": {}}
    preds: dict[str, dict[str, np.ndarray]] = {}
    for w, d in (("validation", va), ("holdout", ho)):
        o = d["o"].to_numpy(float)
        ok = ~np.isnan(o)
        ps = d["p_served"].to_numpy(float)
        out.setdefault("served", {})[w] = {
            "brier": float(brier(ps, o)[ok].mean()),
            "logloss": float(logloss(ps, o)[ok].mean()),
            "constant50_brier": float(brier(np.full(ok.sum(), 0.5), o[ok]).mean()),
        }
    for spec in spec_list(market):
        need_line = spec.line and market == "moneyline"
        fit = fit_spec(spec, tr)
        rec: dict[str, Any] = {
            "desc": spec.desc,
            "fit_train": fit,
            "needs_pit_spread_line": need_line,
            "buildable_2027": not spec.tier,
        }
        for w, d in (("validation", va), ("holdout", ho)):
            o = d["o"].to_numpy(float)
            ok = ~np.isnan(o)
            pc, point = predict_spec(spec, fit, d)
            ps = d["p_served"].to_numpy(float)
            dates = d["date"].to_numpy()[ok]
            preds.setdefault(spec.sid, {})[w] = pc
            r = {
                "brier": float(brier(pc, o)[ok].mean()),
                "logloss": float(logloss(pc, o)[ok].mean()),
                "d_brier_vs_served": clustered(dates, (brier(ps, o) - brier(pc, o))[ok]),
                "d_logloss_vs_served": clustered(dates, (logloss(ps, o) - logloss(pc, o))[ok]),
                "p_range": [float(np.nanmin(pc)), float(np.nanmax(pc))],
                "p_sd": float(np.nanstd(pc)),
            }
            if point is not None and not spec.mu_only:
                a = d["actual"].to_numpy(float)
                r["mae_point"] = float(np.abs(a - point).mean())
                r["mae_served"] = float(np.abs(a - d["mu"].to_numpy(float)).mean())
                r["mae_line"] = float(np.abs(a - d["L"].to_numpy(float)).mean())
            rec[w] = r
        out["specs"][spec.sid] = rec
    # choice: lowest validation log-loss among buildable specs; kept over the shrink reference only if its paired
    # validation log-loss gain vs the shrink has a date-clustered 95% LB > 0
    shrink_id = "C4_shrink" if market != "moneyline" else "M4s_shrink"
    elig = [s for s, r in out["specs"].items() if r["buildable_2027"]]
    best = min(elig, key=lambda s: out["specs"][s]["validation"]["logloss"])
    o = va["o"].to_numpy(float)
    ok = ~np.isnan(o)
    g = clustered(
        va["date"].to_numpy()[ok],
        (logloss(preds[shrink_id]["validation"], o) - logloss(preds[best]["validation"], o))[ok],
    )
    chosen = best if (best == shrink_id or (g["ci95"][0] is not None and g["ci95"][0] > 0)) else shrink_id
    out["choice"] = {"best_validation_logloss": best, "best_vs_shrink_logloss_gain": g, "chosen": chosen}
    nl = [s for s in elig if not out["specs"][s]["needs_pit_spread_line"]]
    if market == "moneyline":
        bnl = min(nl, key=lambda s: out["specs"][s]["validation"]["logloss"])
        g2 = clustered(
            va["date"].to_numpy()[ok],
            (logloss(preds[shrink_id]["validation"], o) - logloss(preds[bnl]["validation"], o))[ok],
        )
        out["choice"]["best_no_line"] = bnl
        lb = g2["ci95"][0]
        out["choice"]["chosen_no_line"] = (
            bnl if (bnl == shrink_id or (lb is not None and lb > 0)) else shrink_id
        )
    out["_preds"] = preds
    return out


def ml_fair_fit(tr: pd.DataFrame) -> dict[str, float]:
    """Spread-implied fair home-win probability: margin ~ N(L + c, s) on train (the ML price proxy)."""
    y = tr["actual"].to_numpy(float) - tr["L"].to_numpy(float)
    y = y[_trim(y)]
    return {"c": float(y.mean()), "s": float(y.std())}


def ml_fair(fit: dict[str, float], d: pd.DataFrame) -> np.ndarray:
    return ev.p_above_line(
        d["L"].to_numpy(float) + fit["c"],
        np.full(len(d), fit["s"]),
        np.zeros(len(d)),
        np.full(len(d), "normal"),
    )


def selection_tables(market: str, H: pd.DataFrame, disc: dict[str, Any]) -> dict[str, Any]:
    """Prior-season bet-selection and staking at the consensus-close proxy price (validation; holdout PROVISIONAL)."""
    chosen = disc["choice"]["chosen"]
    out: dict[str, Any] = {"calibrated_spec": chosen}
    tr = H[H["window"] == "train"].reset_index(drop=True)
    fair_fit = ml_fair_fit(tr) if market == "moneyline" else None
    if fair_fit:
        out["ml_fair_proxy_fit"] = fair_fit
    for w in ("validation", "holdout"):
        d = H[H["window"] == w].reset_index(drop=True)
        dates = d["date"].to_numpy()
        a = d["actual"].to_numpy(float)
        ref = at_line(market, d)
        won_home = np.where(np.isnan(a) | (a == ref), np.nan, (a > ref).astype(float))
        ps, pc = d["p_served"].to_numpy(float), disc["_preds"][chosen][w]
        res: dict[str, Any] = {}
        asks = PROXY_ASKS if market != "moneyline" else (None,)
        for base in asks:
            if market == "moneyline":
                fh = ml_fair(fair_fit, d)
                ask_h, ask_a = fh + ML_PROXY_OVERROUND, 1 - fh + ML_PROXY_OVERROUND
                key = "spread_implied_fair_plus_1c"
            else:
                ask_h = ask_a = np.full(len(d), base)
                key = f"ask_{round(base * 100, 1)}c"
            tab: dict[str, Any] = {}
            for pname, pv in (("served", ps), ("calibrated", pc)):
                eh, ea = pv - ask_h - fp.fee(ask_h), (1 - pv) - ask_a - fp.fee(ask_a)
                home = eh >= ea
                p_side = np.where(home, pv, 1 - pv)
                ask = np.where(home, ask_h, ask_a)
                e_fee = np.where(home, eh, ea)
                e_raw = p_side - ask
                won = np.where(home, won_home, 1 - won_home)
                tab[f"{pname}_edge_band_5_12"] = rule_block(
                    dates, (e_raw >= EDGE_BAND[0]) & (e_raw < EDGE_BAND[1]), won, ask, p_side
                )
                for t in T_GRID:
                    tab[f"{pname}_edge_after_fee_ge_{t:.2f}"] = rule_block(
                        dates, e_fee >= t, won, ask, p_side
                    )
                if market == "moneyline":
                    for lo, hi in itertools.pairwise(ML_PRICE_BUCKETS):
                        m = (e_fee >= 0) & (ask >= lo) & (ask < hi)
                        tab[f"{pname}_edge_ge_0_ask_{int(lo * 100)}_{int(hi * 100)}c"] = rule_block(
                            dates, m, won, ask, p_side, with_ci=False
                        )
                    for cap in CAP_GRID[1:]:
                        tab[f"{pname}_edge_ge_0_cap_{int(cap * 100)}c"] = rule_block(
                            dates, (e_fee >= 0) & (ask <= cap), won, ask, p_side
                        )
            res[key] = tab
        out[w] = res
    # pinned threshold / cap: validation ROI at the main proxy, >= MIN_RULE_BETS bets; else 0 / no cap
    vkey = "spread_implied_fair_plus_1c" if market == "moneyline" else f"ask_{round(PROXY_MAIN * 100, 1)}c"
    vt = out["validation"][vkey]
    cands = [(t, vt[f"calibrated_edge_after_fee_ge_{t:.2f}"]) for t in T_GRID]
    cands = [(t, r) for t, r in cands if r.get("graded", 0) >= MIN_RULE_BETS]
    out["pinned_t"] = max(cands, key=lambda tr_: tr_[1]["roi_net_pct"])[0] if cands else 0.0
    if market == "moneyline":
        cc = [(None, vt["calibrated_edge_after_fee_ge_0.00"])] + [
            (c, vt[f"calibrated_edge_ge_0_cap_{int(c * 100)}c"]) for c in CAP_GRID[1:]
        ]
        cc = [(c, r) for c, r in cc if r.get("graded", 0) >= MIN_RULE_BETS]
        out["pinned_cap"] = max(cc, key=lambda x: x[1]["roi_net_pct"])[0] if cc else None
    return out


def per_season_context(H: pd.DataFrame, market: str) -> list[dict[str, Any]]:
    rows = []
    for s, g in H.groupby("season"):
        o = g["o"].to_numpy(float)
        ok = ~np.isnan(o)
        r = {
            "season": int(s),
            "n": len(g),
            "served_brier": float(brier(g["p_served"].to_numpy(float), o)[ok].mean()),
        }
        if market != "moneyline":
            x, y = (g["mu"] - g["L"]).to_numpy(float), (g["actual"] - g["L"]).to_numpy(float)
            k = _trim(y)
            b = np.polyfit(x[k], y[k], 1)
            r.update(slope_w=float(b[0]), intercept=float(b[1]), sd_mu_minus_line=float(x.std()))
        rows.append(r)
    return rows


def within_date_cov(dates: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Per-row (u - date mean u)(v - date mean v): a within-date shuffle keeps each date's base rate, so only
    within-date resolution can be a leak signal."""
    s = pd.DataFrame({"d": dates, "u": u, "v": v})
    return (
        (s["u"] - s.groupby("d")["u"].transform("mean")) * (s["v"] - s.groupby("d")["v"].transform("mean"))
    ).to_numpy()


def shuffled_validation(market: str, H: pd.DataFrame, disc: dict[str, Any]) -> dict[str, Any]:
    """Plumbing on prior seasons: refit every buildable spec on within-date-shuffled TRAIN outcomes and score its
    resolution on shuffled VALIDATION outcomes; a pass = date-clustered LB of the within-date cov(p, o) > 0."""
    rng_out = {}
    for seed in PLUMB_SEEDS[:2]:
        rng = np.random.default_rng(seed)
        Hs = H.copy()
        # cover / over: the residual vs the row's own line is shuffled, so lines stay with their rows; moneyline:
        # the whole margin is shuffled (the line would still predict the winner after a residual shuffle)
        ref = Hs["L"].to_numpy(float) if market != "moneyline" else np.zeros(len(Hs))
        resid = Hs["actual"].to_numpy(float) - ref
        rs = resid.copy()
        for idx in Hs.groupby("date").indices.values():
            rs[idx] = resid[rng.permutation(idx)]
        Hs["actual"] = ref + rs
        Hs["o"] = outcome(Hs, market)
        tr, va = Hs[Hs["window"] == "train"], Hs[Hs["window"] == "validation"].reset_index(drop=True)
        o = va["o"].to_numpy(float)
        ok = ~np.isnan(o)
        ref_p = np.full(len(va), 0.5)
        passes, n = 0, 0
        for spec in spec_list(market):
            if spec.tier:
                continue
            pc, _ = predict_spec(spec, fit_spec(spec, tr), va)
            dts = va["date"].to_numpy()[ok]
            s = clustered(dts, within_date_cov(dts, (pc - ref_p)[ok], (o - ref_p)[ok]))
            n += 1
            passes += int(s["ci95"][0] is not None and s["ci95"][0] > 0)
        rng_out[str(seed)] = {"candidates": n, "pass": passes, "share": passes / n}
    return rng_out


def cmd_discover(_a: argparse.Namespace) -> int:
    _rule, joined = fw.phase1_joined()
    res: dict[str, Any] = {
        "phase1_rule_sha256": fw.PHASE1_RULE_SHA,
        "outcome_seasons": "<= 2025-26 only",
        "windows": "phase-1: train < 2023-12-18, validation 2023-12-18..2025-02-09, holdout >= "
        "2025-02-09 (already read in phase 1: PROVISIONAL)",
        "markets": {},
    }
    arts: dict[str, Any] = {"fit_window": "all <= 2025-26 rows (train + validation + holdout)", "markets": {}}
    for market in MARKETS:
        H = history_frame(joined, market)
        disc = evaluate_specs(market, H)
        sel = selection_tables(market, H, disc)
        plumb = shuffled_validation(market, H, disc)
        disc.pop("_preds")
        res["markets"][market] = {
            "per_season": per_season_context(H, market),
            "calibration": disc,
            "selection": sel,
            "plumbing_shuffled_validation": plumb,
        }
        specs = {s.sid: s for s in spec_list(market)}
        frozen = {}
        for key in ("chosen", "chosen_no_line"):
            sid = disc["choice"].get(key)
            if sid and sid not in frozen:
                frozen[sid] = {"fit_all_le_2025_26": fit_spec(specs[sid], H), "desc": specs[sid].desc}
        arts["markets"][market] = {
            "chosen": disc["choice"]["chosen"],
            "chosen_no_line": disc["choice"].get("chosen_no_line"),
            "fits": frozen,
            "pinned_t": sel["pinned_t"],
            "pinned_cap": sel.get("pinned_cap"),
            "ml_fair_proxy_fit": sel.get("ml_fair_proxy_fit"),
            "history_mu_minus_line": None
            if market == "moneyline"
            else {"mean": float((H["mu"] - H["L"]).mean()), "sd": float((H["mu"] - H["L"]).std())},
        }
        print(market, "chosen", disc["choice"], "t*", sel["pinned_t"], "cap", sel.get("pinned_cap"))
    res["ideas_tried"] = ideas_log()
    fw.write_json(DISCOVERY, ev._jsonable(res))
    arts["artifact_sha256"] = lc.canonical_sha256(ev._jsonable(arts))
    fw.write_json(ARTIFACTS, ev._jsonable(arts))
    return 0


def ideas_log() -> dict[str, Any]:
    cal = {m: [f"{s.sid}: {s.desc}" for s in spec_list(m)] for m in MARKETS}
    sel = [
        f"edge after fee >= t, t in {list(T_GRID)}, for served and calibrated p (x3 markets)",
        "edge band [5%, 12%) on p - ask, served and calibrated (x3 markets)",
        f"spread/total proxy-ask sensitivity {list(PROXY_ASKS)}",
        f"moneyline price buckets {list(ML_PRICE_BUCKETS)} and favourite caps {[c for c in CAP_GRID if c]}",
        "sizing: flat 1U vs edge-scaled 1.0-2.0U vs quarter-Kelly (cap 2U), on every rule",
    ]
    n_cal = sum(len(v) for v in cal.values())
    n_sel = 3 * 2 * (len(T_GRID) + 1) + 2 * (len(ML_PRICE_BUCKETS) - 1 + len(CAP_GRID) - 1)
    return {
        "calibration_specs": cal,
        "selection_rules": sel,
        "n_calibration_specs": n_cal,
        "n_selection_rules_per_proxy": n_sel,
        "K_discovery_total": n_cal + n_sel,
        "K_confirmatory": K_FAMILY,
    }


# ============================================================================================ 2026-27 cohort
def _calib_probs(
    market: str, d: pd.DataFrame, arts: dict[str, Any], sid: str
) -> tuple[np.ndarray, np.ndarray | None]:
    spec = {s.sid: s for s in spec_list(market)}[sid]
    return predict_spec(spec, arts["markets"][market]["fits"][sid]["fit_all_le_2025_26"], d)


def _dso(day: str) -> float:
    return float((date.fromisoformat(day) - date.fromisoformat(OPENER_2027)).days)


def pit_spread_lines(ledger_rows: list[dict[str, Any]]) -> dict[str, list[tuple[str, float]]]:
    """Every pre-tip ncaab-spread-v7 flat row's home line by event: (created_at_utc, line_home)."""
    out: dict[str, list[tuple[str, float]]] = {}
    for r in ledger_rows:
        if r["model_id"] != "ncaab-spread-v7" or r.get("line") is None:
            continue
        sel = str(r["selection"]).lower()
        if sel not in ("home", "away") or fw.parse_utc(r["created_at_utc"]) >= fw.parse_utc(
            r["event_start_utc"]
        ):
            continue
        out.setdefault(str(r["event_id"]), []).append(
            (r["created_at_utc"], fw.home_line(sel, float(r["line"])))
        )
    return out


def pit_line_for(lines: dict[str, list[tuple[str, float]]], event_id: str, decision_utc: str) -> float | None:
    t = fw.parse_utc(decision_utc)
    c = [(fw.parse_utc(ts), lh) for ts, lh in lines.get(str(event_id), []) if fw.parse_utc(ts) <= t]
    return max(c)[1] if c else None


def build_cohort(ledger_db: Path) -> list[dict[str, Any]]:
    """Outcome-free: the addendum-3 served game rows (accuracy) and the addendum-1 first-sighting keys (PnL)."""
    ledger_rows, _ = fw.load_ledger_rows(ledger_db)
    by_pick = {r["pick_id"]: r for r in ledger_rows}
    lines = pit_spread_lines(ledger_rows)
    srv = pd.DataFrame(fw.read_jsonl(fa.SERVED_ROWS))
    srv = srv[srv["no_call"].isna()]
    keys = pd.DataFrame(fw.read_jsonl(fw.ROWS_PATH))
    keys = keys[keys["no_call"].isna()]
    out = []
    for role, df in (("game", srv), ("key", keys)):
        for r in df.to_dict("records"):
            mk = r["market_type"]
            if r["model_id"] != MODEL_OF[mk]:
                continue
            rec = {
                k: r.get(k)
                for k in (
                    "pick_id",
                    "model_id",
                    "market_type",
                    "selection",
                    "event_id",
                    "espn_event_id",
                    "home_team",
                    "away_team",
                    "game_day",
                    "created_at_utc",
                    "event_start_utc",
                    "espn_neutral",
                )
            }
            rec["role"] = role
            if mk == "moneyline":
                lr = by_pick.get(r["pick_id"], {})
                # forward_rows carry NaN (not None) for the moneyline mean and home probability
                mu = fw._float(r.get("mu"))
                if mu is None:
                    mu = fw._float(lr.get("f_expected_margin"))
                p_home = fw._float(r.get("p_home_or_over_served"))
                if p_home is None:
                    ps = fw._float(r.get("p_serving"))
                    p_home = None if ps is None else (ps if str(r["selection"]).lower() == "home" else 1 - ps)
                rec.update(
                    mu=mu, p_served_home=p_home, L=pit_line_for(lines, r["event_id"], r["created_at_utc"])
                )
            else:
                rec.update(mu=r["mu"], L=r["line_home"], p_served_home=r["p_home_or_over_served"])
            if role == "key":
                rec.update(ask=r["ask"], ledger_edge=r.get("edge"))
            out.append(rec)
    return out


def cohort_frame(rows: list[dict[str, Any]], market: str, role: str) -> pd.DataFrame:
    d = pd.DataFrame([r for r in rows if r["market_type"] == market and r["role"] == role]).reset_index(
        drop=True
    )
    d["p_served"] = d["p_served_home"].astype(float)
    d["dso"] = d["game_day"].map(_dso)
    d["early"] = (d["dso"] < 28).astype(float)
    d["neutral"] = d["espn_neutral"].astype(bool).astype(float)
    d["date"] = d["game_day"]
    d["L"] = d["L"].astype(float)
    d["mu"] = d["mu"].astype(float)
    return d


def calibrated(market: str, d: pd.DataFrame, arts: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Pinned family member's P(home / over) for 2026-27 rows; moneyline uses the no-line spec unless the PIT spread
    line coverage cleared ML_LINE_COVERAGE_MIN (decided outcome-free, before the pin)."""
    m = arts["markets"][market]
    sid = m["family_member"]
    p, _ = _calib_probs(market, d, arts, sid)
    return p, sid


def pinned_bets(market: str, k: pd.DataFrame, arts: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per first-sighting key (the key's own side and ask): the pinned PnL rules. Outcome-free."""
    sel = k["selection"].str.lower().to_numpy()
    home = np.isin(sel, ["home", "over"])
    ask = k["ask"].astype(float).to_numpy()
    fee = fp.fee(ask)
    ph_c, _ = calibrated(market, k, arts)
    ph_s = k["p_served"].to_numpy(float)
    pc, ps = np.where(home, ph_c, 1 - ph_c), np.where(home, ph_s, 1 - ph_s)
    t = arts["markets"][market]["pinned_t"]
    edge = k["ledger_edge"].astype(float).to_numpy()
    rules = {
        "served_as_served": np.ones(len(k), bool),
        "served_ledger_edge_5_12": (edge >= EDGE_BAND[0]) & (edge < EDGE_BAND[1]),
        "control_served_p_edge_after_fee_ge_0": ps - ask - fee >= 0,
        "calibrated_edge_after_fee_ge_t": np.nan_to_num(pc - ask - fee, nan=-1) >= t,
        "calibrated_band_5_12": (np.nan_to_num(pc - ask, nan=-1) >= EDGE_BAND[0]) & (pc - ask < EDGE_BAND[1]),
    }
    if market != "moneyline":
        rules["price_only_p50_edge_after_fee_ge_0"] = 0.5 - ask - fee >= 0
    else:
        cap = arts["markets"][market]["pinned_cap"]
        if cap is not None:
            rules["calibrated_edge_ge_t_cap"] = rules["calibrated_edge_after_fee_ge_t"] & (ask <= cap)
    return {"_p_cal_side": pc, "_p_served_side": ps, "_ask": ask, **rules}


def cmd_cohort(a: argparse.Namespace) -> int:
    arts = json.loads(ARTIFACTS.read_text(encoding="utf-8"))
    rows = build_cohort(Path(a.ledgers_db))
    # pinned family member per market (moneyline: PIT spread line coverage gate, outcome-free)
    cov_ml = None
    for market in MARKETS:
        m = arts["markets"][market]
        fam = m["chosen"]
        if market == "moneyline":
            g = cohort_frame(rows, market, "game")
            cov_ml = float(g["L"].notna().mean())
            if cov_ml < ML_LINE_COVERAGE_MIN and spec_needs_line(market, fam):
                fam = m["chosen_no_line"]
        m["family_member"] = fam
    arts["ml_pit_spread_line_coverage_games"] = cov_ml
    arts.pop("artifact_sha256", None)
    arts["artifact_sha256"] = lc.canonical_sha256(ev._jsonable(arts))
    fw.write_json(ARTIFACTS, arts)
    for r in rows:  # frozen calibrated probability per row, stored outcome-free
        r["p_cal_home"] = None
    for market in MARKETS:
        for role in ("game", "key"):
            d = cohort_frame(rows, market, role)
            p, _ = calibrated(market, d, arts)
            pm = dict(zip(d["pick_id"], p, strict=True))
            for r in rows:
                if r["market_type"] == market and r["role"] == role:
                    v = pm.get(r["pick_id"])
                    r["p_cal_home"] = None if v is None or not np.isfinite(v) else float(v)
    fw.write_jsonl(COHORT, rows)
    man = {
        "outcome_free": True,
        "rows": len(rows),
        "sha256": fw.sha_file(COHORT),
        "sources": {
            "served_event_rows": fw.sha_file(fa.SERVED_ROWS),
            "forward_rows": fw.sha_file(fw.ROWS_PATH),
        },
        "ledger": "read-only mode=ro; moneyline mu from f_expected_margin; PIT spread line = latest pre-tip "
        "ncaab-spread-v7 flat row for the event created at or before the moneyline row",
        "artifacts_sha256": fw.sha_file(ARTIFACTS),
    }
    fw.write_json(COHORT_MANIFEST, man)
    print(json.dumps({k: man[k] for k in ("rows", "sha256")}), "ml line coverage", cov_ml)
    return 0


def spec_needs_line(market: str, sid: str) -> bool:
    return market == "moneyline" and {s.sid: s for s in spec_list(market)}[sid].line


# ============================================================================================ coverage / MDE
def cmd_coverage(_a: argparse.Namespace) -> int:
    arts = json.loads(ARTIFACTS.read_text(encoding="utf-8"))
    disc = json.loads(DISCOVERY.read_text(encoding="utf-8"))
    rows = fw.read_jsonl(COHORT)
    out: dict[str, Any] = {
        "outcome_free": True,
        "as_of_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "last_game_day": fw.LAST_GAME_DAY,
        "K": K_FAMILY,
        "markets": {},
    }
    z = stats.norm.ppf(1 - 0.05 / (2 * K_FAMILY)) + stats.norm.ppf(0.80)
    for market in MARKETS:
        g = cohort_frame(rows, market, "game")
        g = g[g["game_day"] <= fw.LAST_GAME_DAY]
        k = cohort_frame(rows, market, "key")
        k = k[k["game_day"] <= fw.LAST_GAME_DAY]
        fam = arts["markets"][market]["family_member"]
        sd = disc["markets"][market]["calibration"]["specs"][fam]["holdout"]["d_brier_vs_served"]["se"]
        n_ho = disc["markets"][market]["calibration"]["specs"][fam]["holdout"]["d_brier_vs_served"]["n"]
        per_row_sd = (
            sd * math.sqrt(n_ho) if sd else None
        )  # clustered SE x sqrt(n): a design-effect-inclusive SD
        ok = g["p_cal_home"].notna()
        rec = {
            "family_member": fam,
            "games": len(g),
            "games_with_candidate": int(ok.sum()),
            "dates": int(g["game_day"].nunique()),
            "date_range": [g["game_day"].min(), g["game_day"].max()],
            "verdict_if_run": "INSUFFICIENT-N" if g["game_day"].nunique() < N_MIN_DATES else "scorable",
            "brier_mde": None if not per_row_sd else z * per_row_sd / math.sqrt(max(int(ok.sum()), 1)),
            "phase1_holdout_effect": disc["markets"][market]["calibration"]["specs"][fam]["holdout"][
                "d_brier_vs_served"
            ]["point"],
            "p_served_home_sd": float(g["p_served"].std()),
            "p_cal_home_sd": float(g["p_cal_home"].std()),
            "p_cal_home_range": [float(g["p_cal_home"].min()), float(g["p_cal_home"].max())],
        }
        if market != "moneyline":
            x = g["mu"] - g["L"]
            rec["mu_minus_line_2027"] = {"mean": float(x.mean()), "sd": float(x.std())}
            rec["mu_minus_line_history"] = arts["markets"][market]["history_mu_minus_line"]
        else:
            rec["pit_spread_line_coverage_games"] = float(g["L"].notna().mean())
            rec["pit_spread_line_coverage_keys"] = float(k["L"].notna().mean())
        kk = k.copy()
        kk["p_cal_home"] = kk["p_cal_home"].astype(float)
        bets = pinned_bets(market, kk, arts)
        rec["keys"] = len(k)
        rec["key_dates"] = int(k["game_day"].nunique())
        rec["pinned_rule_bet_counts"] = {r: int(v.sum()) for r, v in bets.items() if not r.startswith("_")}
        rec["pinned_t"] = arts["markets"][market]["pinned_t"]
        rec["pinned_cap"] = arts["markets"][market].get("pinned_cap")
        out["markets"][market] = rec
    fw.write_json(COVERAGE, out)
    print(json.dumps(out, indent=1))
    return 0


# ============================================================================================ addendum
def build_addendum() -> dict[str, Any]:
    arts = json.loads(ARTIFACTS.read_text(encoding="utf-8"))
    return {
        "id": "ncaab-inv-calibration-261127-addendum",
        "date": "2026-11-27",
        "operator_instruction": "investigate NCAAB, and find ways and test accuracy and profitability",
        "angle": "probability calibration, uncertainty and bet selection",
        "not_a_promotion": "research only; nothing served, wired, or edited in src/config/calibrators/ledger/state",
        "relation": {
            "phase1_rule": fw.PHASE1_RULE_SHA,
            "addendum_1": fw.addendum_sha(),
            "addendum_2": fp.add2_sha(),
            "addendum_3": fa.add3_sha(),
            "addendum_4_challenger": CHALLENGER_ADD4_SHA,
        },
        "discovery": {
            "sha256": fw.sha_file(DISCOVERY),
            "seasons": "<= 2025-26 only; specs fit on phase-1 train, "
            "chosen on validation (lowest validation log-loss among buildable specs; kept over the shrink "
            "reference only if its paired log-loss gain LB > 0); holdout PROVISIONAL",
        },
        "frozen_fits": {
            "path": "outputs/ncaab/inv_calibration_261127/frozen_calibrators.json",
            "file_sha256": fw.sha_file(ARTIFACTS),
            "fit_window": "all <= 2025-26 rows",
        },
        "cohort": {
            "path": "outputs/ncaab/inv_calibration_261127/cohort_2027.jsonl",
            "sha256": fw.sha_file(COHORT),
            "coverage_sha256": fw.sha_file(COVERAGE),
            "last_game_day": fw.LAST_GAME_DAY,
        },
        "family": {
            "K": K_FAMILY,
            "members": {
                m: {
                    "metric": {"spread": "cover", "total": "over", "moneyline": "home-win"}[m] + " Brier, "
                    "served - calibrated (> 0 = calibrated more accurate), one row per game, at the served "
                    "row's own line",
                    "spec": arts["markets"][m]["family_member"],
                }
                for m in MARKETS
            },
            "test": "two-sided date-clustered bootstrap (4000, seed 17), Holm over K; INSUFFICIENT-N if < 10 game "
            "dates; labels IMPROVES-ACCURACY / NO-DIFFERENCE / WORSE / INSUFFICIENT-N",
        },
        "descriptive": [
            "log-loss, accuracy, calibration bins, constant-50% Brier, point MAE of line-anchored specs",
            "every other discovery spec on the same games",
            "PnL (all rules, all sizings)",
        ],
        "pnl": {
            "unit": "first-sighting key at the real two-sided ask (archived_two_sided_bbo), key's own side, 1U flat, "
            "net of 0.07 p (1 - p); spread = ncaab-spread-v7 from 2026-11-21; pushes 0 and excluded",
            "rules": [
                "served as served",
                "served ledger edge [5%, 12%)",
                "CONTROL: served p - ask - fee >= 0",
                "PRICE-ONLY (spread/total): 0.5 - ask - fee >= 0",
                "CALIBRATED: calibrated p - ask - fee >= pinned t",
                "CALIBRATED band [5%, 12%) on p - ask",
                "moneyline: CALIBRATED + pinned favourite cap",
            ],
            "pinned_t": {m: arts["markets"][m]["pinned_t"] for m in MARKETS},
            "pinned_cap_moneyline": arts["markets"]["moneyline"].get("pinned_cap"),
            "sizing": "flat 1U, edge-scaled 1.0-2.0U (src ledger._edge_sized_units), quarter-Kelly 1U = 1% cap 2U",
            "paired": "calibrated rule - control and - price-only per key (no bet = 0), date-clustered",
            "label": "descriptive only",
        },
        "plumbing": f"within-date shuffled outcomes, seeds {list(PLUMB_SEEDS)}: share of (member x seed) whose "
        f"within-date resolution cov(p, o) has a date-clustered LB > 0; STOP if > {LEAK_SHARE}",
        "price_format": "percent or cents only",
        "transfer_caveats_stated_before_the_read": [
            (
                "history is the served export against the ESPN close; 2026-27 is live v6 / v7 / v7m against the "
                "Polymarket decision line, a less efficient line than the close"
            ),
            (
                "outcome-free spread/total mu - line SD: see coverage_mde.json (total 2.89 in 2026-27 vs 4.40 history: "
                "live v6 shrinks toward the Polymarket mid, so a frozen shrink of served p does not transfer exactly)"
            ),
            (
                "C4 shrink acts on served p; live scales differ from history (spread 10.71 vs ~9.97, total ~19.5 vs "
                "~18.4), which makes live p slightly less extreme before the shrink"
            ),
            (
                "moneyline served p in 2026-27 is the stored v7m probability (about 1.5 points below a plain t8 of "
                "mu/scale); the M6 calibrator uses mu and the PIT spread line only, not served p"
            ),
            (
                "the <= 11-26 window has been read four times before; the -2.0 total bias was known. No intercept, "
                "shift or spec choice here used 2026-27 outcomes: every choice is the pre-stated validation rule"
            ),
        ],
    }


def cmd_pin(_a: argparse.Namespace) -> int:
    ADD_PATH.write_text(
        json.dumps(ev._jsonable(build_addendum()), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    sha = add_sha()
    ADD_STAMP.write_text(f"{sha}  addendum_inv_calibration_261127.json\n", encoding="utf-8")
    print(sha)
    return 0


def add_sha() -> str:
    return lc.canonical_sha256(json.loads(ADD_PATH.read_text(encoding="utf-8")))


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
    if fw.sha_file(ARTIFACTS) != add["frozen_fits"]["file_sha256"]:
        fw.refuse("frozen calibrators differ from the addendum")
    if fw.sha_file(COHORT) != add["cohort"]["sha256"]:
        fw.refuse("cohort differs from the addendum")
    if git is not None:
        for rel in (ADD_REL, ADD_STAMP_REL, "outputs/ncaab/inv_calibration_261127/coverage_mde.json"):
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
    return any(
        json.loads(x).get("addendum_sha256") == sha
        for x in p.read_text(encoding="utf-8").splitlines()
        if x.strip()
    )


def append_read_line(sha: str, path: Path | None = None) -> None:
    p = path or READ_LOG
    if read_logged(sha, p):
        fw.refuse("2026-27 outcomes were already read under this addendum sha (one read only)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "addendum_sha256": sha,
                    "at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                    "calib_py_sha256": fw.sha_file(Path(__file__)),
                    "last_game_day": fw.LAST_GAME_DAY,
                },
                sort_keys=True,
            )
            + "\n"
        )


# ============================================================================================ the read
def join(d: pd.DataFrame, finals: dict, market: str) -> pd.DataFrame:
    j, _ = fw.join_outcomes(d, finals, True)
    j["actual"] = j["actual_total"] if market == "total" else j["actual_margin"]
    j["o"] = outcome(j, market)
    return j


def _shuffle_o(d: pd.DataFrame, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    o = d["o"].to_numpy(float).copy()
    for idx in d.groupby("date").indices.values():
        o[idx] = o[rng.permutation(idx)]
    return o


def plumbing_2027(games: dict[str, pd.DataFrame]) -> dict[str, Any]:
    n, passes, served_gain_pass = 0, 0, 0
    for g in games.values():
        pc = g["p_cal_home"].to_numpy(float)
        ps = g["p_served"].to_numpy(float)
        for seed in PLUMB_SEEDS:
            o = _shuffle_o(g, seed)
            ok = ~np.isnan(o) & ~np.isnan(pc)
            if not ok.any():
                continue
            dts = g["date"].to_numpy()[ok]
            s = clustered(dts, within_date_cov(dts, pc[ok], o[ok]))
            n += 1
            passes += int(s["ci95"][0] is not None and s["ci95"][0] > 0)
            sg = clustered(g["date"].to_numpy()[ok], (brier(ps, o) - brier(pc, o))[ok])
            served_gain_pass += int(sg["ci95"][0] is not None and sg["ci95"][0] > 0)
    share = passes / n if n else 0.0
    return {
        "tests": n,
        "resolution_pass": passes,
        "share": share,
        "stop": share > LEAK_SHARE,
        "served_minus_calibrated_brier_LB_gt_0_on_shuffled": served_gain_pass,
        "note": "the served-vs-calibrated Brier gain can be positive on shuffled outcomes (shrinking an "
        "overconfident p wins under no signal); that is mechanical, not a leak",
    }


def score_games(market: str, g: pd.DataFrame, arts: dict[str, Any]) -> dict[str, Any]:
    o = g["o"].to_numpy(float)
    pc, ps = g["p_cal_home"].to_numpy(float), g["p_served"].to_numpy(float)
    ok = ~np.isnan(o) & ~np.isnan(pc)
    dates = g["date"].to_numpy()[ok]
    out: dict[str, Any] = {
        "games": int(ok.sum()),
        "dates": len(set(dates.tolist())),
        "family_member": arts["markets"][market]["family_member"],
    }
    for nm, p in (("served", ps), ("calibrated", pc), ("constant_50", np.full(len(g), 0.5))):
        out[nm] = {
            "brier": float(brier(p, o)[ok].mean()),
            "logloss": float(logloss(p, o)[ok].mean()),
            "accuracy": float(((p[ok] > 0.5) == (o[ok] == 1)).mean()),
            "calibration": fa.calibration_table(p[ok], o[ok]),
        }
    out["d_brier"] = clustered(dates, (brier(ps, o) - brier(pc, o))[ok])
    out["d_logloss"] = clustered(dates, (logloss(ps, o) - logloss(pc, o))[ok])
    out["d_brier_vs_constant50"] = clustered(
        dates, (brier(np.full(ok.sum(), 0.5), o[ok]) - brier(pc[ok], o[ok]))
    )
    # descriptive: every buildable discovery spec, frozen on the same discovery fit (train-fit), same games
    desc = {}
    disc_specs = json.loads(DISCOVERY.read_text(encoding="utf-8"))["markets"][market]["calibration"]["specs"]
    for spec in spec_list(market):
        if spec.tier:
            continue
        p2, point = predict_spec(spec, disc_specs[spec.sid]["fit_train"], g)
        m = ok & ~np.isnan(p2)
        r = {
            "games": int(m.sum()),
            "brier": float(brier(p2, o)[m].mean()) if m.any() else None,
            "d_brier_vs_served": clustered(g["date"].to_numpy()[m], (brier(ps, o) - brier(p2, o))[m]),
        }
        if point is not None and not spec.mu_only and market != "moneyline":
            a = g["actual"].to_numpy(float)
            mm = m & ~np.isnan(a)
            r["mae_point"] = float(np.abs(a - point)[mm].mean())
            r["d_mae_vs_served"] = clustered(
                g["date"].to_numpy()[mm], (np.abs(a - g["mu"].to_numpy(float)) - np.abs(a - point))[mm]
            )
            r["mae_line"] = float(np.abs(a - g["L"].to_numpy(float))[mm].mean())
        desc[spec.sid] = r
    out["descriptive_specs_train_fit"] = desc
    if market != "moneyline":
        a = g["actual"].to_numpy(float)
        m = ~np.isnan(a)
        out["served_mae"] = float(np.abs(a - g["mu"].to_numpy(float))[m].mean())
        out["line_mae"] = float(np.abs(a - g["L"].to_numpy(float))[m].mean())
        out["served_bias"] = float((a - g["mu"].to_numpy(float))[m].mean())
        out["line_bias"] = float((a - g["L"].to_numpy(float))[m].mean())
    return out


def score_keys(market: str, k: pd.DataFrame, arts: dict[str, Any]) -> dict[str, Any]:
    bets = pinned_bets(market, k, arts)
    sel = k["selection"].str.lower().to_numpy()
    side = np.where(np.isin(sel, ["home", "over"]), 1.0, -1.0)
    ref = at_line(market, k)
    won = fp.side_won(side, k["actual"].to_numpy(float), ref)
    ask, dates = bets["_ask"], k["date"].to_numpy()
    out: dict[str, Any] = {"keys": len(k)}
    for name, b in bets.items():
        if name.startswith("_"):
            continue
        p_side = bets["_p_served_side"] if not name.startswith("calibrated") else bets["_p_cal_side"]
        out[name] = rule_block(dates, b & ~np.isnan(ask), won, ask, np.nan_to_num(p_side, nan=0.5))
    pnl = np.nan_to_num(side_pnl(won, ask), nan=0.0)
    cal = bets["calibrated_edge_after_fee_ge_t"]
    for ref_name in ("control_served_p_edge_after_fee_ge_0", "price_only_p50_edge_after_fee_ge_0"):
        if ref_name in bets:
            diff = np.where(cal, pnl, 0.0) - np.where(bets[ref_name], pnl, 0.0)
            okm = ~np.isnan(k["actual"].to_numpy(float))
            out[f"calibrated_minus_{ref_name}"] = {
                **clustered(dates[okm], diff[okm]),
                "units": float(diff[okm].sum()),
            }
    return out


def cmd_read(a: argparse.Namespace) -> int:
    sha = guard()
    fw.require_opt_in(a.allow_2027_outcomes, "2026-27 outcomes (inv calibration read)")
    arts = json.loads(ARTIFACTS.read_text(encoding="utf-8"))
    rows = fw.read_jsonl(COHORT)
    append_read_line(sha)
    finals = fw.index_final_scores()
    games, keys = {}, {}
    for market in MARKETS:
        g = cohort_frame(rows, market, "game")
        g["p_cal_home"] = g["p_cal_home"].astype(float)
        games[market] = join(g[g["game_day"] <= fw.LAST_GAME_DAY].reset_index(drop=True), finals, market)
        k = cohort_frame(rows, market, "key")
        k["p_cal_home"] = k["p_cal_home"].astype(float)
        keys[market] = join(k[k["game_day"] <= fw.LAST_GAME_DAY].reset_index(drop=True), finals, market)
    plumb = plumbing_2027(games)
    res: dict[str, Any] = {"addendum_sha256": sha, "plumbing": plumb}
    if plumb["stop"]:
        res["stopped"] = "plumbing share above the leak line"
    else:
        fam = {m: score_games(m, games[m], arts) for m in MARKETS}
        ps = {m: fam[m]["d_brier"]["p_two_sided"] for m in MARKETS}
        order = sorted(MARKETS, key=lambda m: ps[m])
        holm, run = {}, 0.0
        for i, m in enumerate(order):
            run = max(run, min(1.0, (K_FAMILY - i) * ps[m]))
            holm[m] = run
        for m in MARKETS:
            f = fam[m]
            if f["dates"] < N_MIN_DATES:
                lab = "INSUFFICIENT-N"
            elif holm[m] < 0.05:
                lab = "IMPROVES-ACCURACY" if f["d_brier"]["point"] > 0 else "WORSE"
            else:
                lab = "NO-DIFFERENCE"
            f["holm_p"], f["verdict"] = holm[m], lab
        res["family"] = fam
        res["pnl"] = {m: score_keys(m, keys[m], arts) for m in MARKETS}
    fw.write_json(RESULT, ev._jsonable(res))
    print(f"wrote {RESULT}")
    return 0


STAGES: dict[str, Callable[[argparse.Namespace], int]] = {
    "discover": cmd_discover,
    "cohort": cmd_cohort,
    "coverage": cmd_coverage,
    "pin": cmd_pin,
    "verify-pin": cmd_verify_pin,
    "read": cmd_read,
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=list(STAGES))
    p.add_argument("--ledgers-db", default=str(fw.DEFAULT_LEDGER))
    p.add_argument("--allow-2027-outcomes", action="store_true")
    a = p.parse_args(argv)
    return STAGES[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
