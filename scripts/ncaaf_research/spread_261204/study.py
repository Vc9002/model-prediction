"""NCAAF-5 (v5.2 cover probability) and NCAAF-6 (margin compression, v7.1 weeks 1-4), pinned in
``outputs/ncaaf/spread_261204/PIN.md``. Research only; reads stored per-game files, writes one JSON.

Imports nothing from other research modules on purpose: some of them rebuild caches or append read logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, ndtr, ndtri
from scipy.stats import t as student_t

OUT = Path(__file__).resolve().parents[3] / "outputs" / "ncaaf" / "spread_261204"
DATA_ROOT = Path("E:/MP/data/research")
FILES = {
    "baseline": ("ncaaf_lab_261127/baseline/baseline_predictions.parquet", "3f7aec7d43e579f3"),
    "prior_rows": ("ncaaf_lab_261127/inputs/v5_replay_rows.jsonl", "5cab58027f83e1a6"),
    "rows_2026": ("ncaaf_v7_work/v5_replay_rows.jsonl", "68caa21f0fc0f4e3"),
    "v5_2026": ("ncaaf_lab_261127/forward/v5_2026_close.jsonl", "59e773afd5573a3f"),
    "scored_2026": ("ncaaf_lab_261127/forward/scored_rows.npz", "5e504c767e1201ed"),
}
CUTOFF_2026 = "2026-11-15T06:28:59"  # sealed_tests A7: nothing at or after this kickoff is loaded
V5_INTERCEPT, V5_SLOPE = -0.4143, 1.3189
BLOWOUT_THRESHOLD, BLOWOUT_SCALE = 21.5, 0.025
SEED, RESAMPLES, SLOPE_RESAMPLES = 261204, 20_000, 2_000
TEST_SEASONS = tuple(range(2019, 2026))
PRIMARY_SEASONS = (2023, 2024, 2025)
REF_SEASONS = tuple(range(2017, 2026))
COVER_CANDIDATES = ("logit", "width_cover", "width_resid")
STRETCH_CANDIDATES = ("games", "class", "hinge")
COVER_ALPHA = 0.05 / 3
STRETCH_ALPHA = 0.05 / 6
HINGE_AT = 14.0
MU_BANDS = (0.0, 7.0, 14.0, 21.0, math.inf)


# ================================================================================================ pure helpers
def logit(q: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def logit_shrink(q: np.ndarray, s: float) -> np.ndarray:
    return expit(s * logit(q))


def width_scale(q: np.ndarray, k: float | np.ndarray) -> np.ndarray:
    """P(cover) after multiplying the margin SD by k with the mean unchanged (exact for a Normal margin)."""
    return ndtr(ndtri(np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)) / k)


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (p - y) ** 2


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_logit_slope(q: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Maximum-likelihood s for sigmoid(s * logit(q)), no intercept (Newton; the likelihood is concave)."""
    x = logit(q)
    w = np.ones_like(x) if weights is None else weights
    s = 0.0
    for _ in range(50):
        p = expit(s * x)
        hess = float(np.sum(w * p * (1 - p) * x * x))
        if hess <= 0:
            break
        step = float(np.sum(w * (y - p) * x)) / hess
        s += step
        if abs(step) < 1e-10:
            break
    return s


def calibration_line(q: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of the logistic regression of y on logit(q). A flat q has no slope: (nan, nan)."""
    x = logit(q)
    if np.ptp(x) < 1e-9:
        return math.nan, math.nan
    design = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(100):
        p = expit(design @ beta)
        hess = design.T @ (design * (p * (1 - p))[:, None])
        step = np.linalg.solve(hess, design.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def fit_width_cover(q: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(
        lambda lk: float(log_loss(width_scale(q, math.exp(lk)), y).sum()),
        bounds=(math.log(0.5), math.log(1000.0)),
        method="bounded",
        options={"xatol": 1e-8},
    )
    return float(math.exp(res.x))


def fit_width_resid(actual: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((actual - mu) / sd) ** 2)))


def widen_factor(line: np.ndarray) -> np.ndarray:
    return 1.0 + BLOWOUT_SCALE * np.clip(np.abs(line) - BLOWOUT_THRESHOLD, 0.0, 15.0)


def cluster_label(season: int, week: int, eastern_date: str) -> str:
    month = eastern_date[5:7]
    return f"{season}-post" if month in ("12", "01") else f"{season}-w{week:02d}"


def is_early(week: int, eastern_date: str) -> bool:
    return week <= 4 and eastern_date[5:7] in ("08", "09", "10")


def cluster_boot(
    values: Sequence[np.ndarray], labels: np.ndarray, *, resamples: int = RESAMPLES, seed: int = SEED
) -> np.ndarray:
    """Cluster-bootstrap draws of the mean of each array in ``values`` (same draws for all): (len, resamples)."""
    _, inv = np.unique(labels, return_inverse=True)
    k = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=k).astype(float)
    sums = np.stack([np.bincount(inv, weights=v, minlength=k) for v in values])
    rng = np.random.default_rng(seed)
    out = np.empty((len(values), resamples))
    for start in range(0, resamples, 2000):
        idx = rng.integers(0, k, size=(min(2000, resamples - start), k))
        out[:, start : start + len(idx)] = sums[:, idx].sum(axis=2) / counts[idx].sum(axis=1)
    return out


def interval(
    diff: np.ndarray, labels: np.ndarray, alpha: float, *, resamples: int = RESAMPLES
) -> dict[str, Any]:
    draws = cluster_boot([diff], labels, resamples=resamples)[0]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    blo, bhi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "n": len(diff),
        "clusters": len(np.unique(labels)),
        "diff": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "ci_bonf": [float(blo), float(bhi)],
    }


def cover_verdict(primary: Mapping[str, Any], forward: Mapping[str, Any]) -> str:
    """``primary`` / ``forward``: {"vs_raw" | "vs_half": {"brier" | "log_loss": interval}} per pool."""

    def below(block: Mapping[str, Any]) -> bool:
        return all(block[m]["ci_bonf"][1] < 0 for m in ("brier", "log_loss"))

    if not (
        below(primary["vs_raw"]) and all(forward["vs_raw"][m]["diff"] < 0 for m in ("brier", "log_loss"))
    ):
        return "not supported"
    return "supported, informative" if below(primary["vs_half"]) else "supported, calibration only"


def design(arm: str, mu: np.ndarray, games: np.ndarray, fcs: np.ndarray) -> np.ndarray:
    one = np.ones_like(mu)
    if arm == "linear":
        return np.column_stack([one, mu])
    if arm == "games":
        return np.column_stack([one, mu, mu * np.maximum(0.0, 4.0 - games) / 4.0])
    if arm == "class":
        f = fcs.astype(float)
        return np.column_stack([1 - f, f, (1 - f) * mu, f * mu])
    if arm == "hinge":
        return np.column_stack([one, mu, np.sign(mu) * np.maximum(np.abs(mu) - HINGE_AT, 0.0)])
    raise ValueError(arm)


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(x, y, rcond=None)[0]


def slope_fit(actual: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    if len(actual) < 10:
        return {"n": len(actual)}
    x = np.column_stack([np.ones_like(pred), pred])
    beta = ols(x, actual)
    resid = actual - x @ beta
    cov = np.linalg.inv(x.T @ x) * float(resid @ resid) / (len(actual) - 2)
    return {
        "n": len(actual),
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "slope_se_iid": float(math.sqrt(cov[1, 1])),
        "resid_sd": float(resid.std(ddof=2)),
    }


def decompose(actual: np.ndarray, mu: np.ndarray) -> dict[str, float]:
    """MAE = G_bias + G_slope + R, from in-window (oracle) recalibrations; diagnostic only."""
    raw = float(np.abs(actual - mu).mean())
    shifted = float(np.abs(actual - mu - (actual - mu).mean()).mean())
    x = np.column_stack([np.ones_like(mu), mu])
    recal = float(np.abs(actual - x @ ols(x, actual)).mean())
    return {"mae": raw, "g_bias": raw - shifted, "g_slope": shifted - recal, "r_scatter": recal}


def prediction_interval(reference: Sequence[float]) -> tuple[float, float]:
    r = np.asarray(reference, float)
    half = float(student_t.ppf(0.975, len(r) - 1)) * float(r.std(ddof=1)) * math.sqrt(1 + 1 / len(r))
    return float(r.mean() - half), float(r.mean() + half)


def cause_call(delta: float, excess: float, unusual: bool | None) -> str:
    """``unusual`` None: the pinned rule uses the 25% share alone (composition)."""
    if excess <= 0:
        return "not called (no excess)"
    if delta < 0.25 * excess:
        return "ruled out"
    return "cause" if unusual is None or unusual else "inconclusive"


def cell_keys(mu: np.ndarray, fcs: np.ndarray, conf: np.ndarray) -> np.ndarray:
    band = np.searchsorted(MU_BANDS, np.abs(mu), side="right") - 1
    cls = np.where(fcs, "fcs", np.where(conf, "conf", "nonconf"))
    return np.array([f"{c}|{b}" for c, b in zip(cls, band, strict=True)])


def reweighted_mae(
    ref_err: np.ndarray, ref_cells: np.ndarray, target_cells: np.ndarray
) -> tuple[float, float]:
    """Reference absolute error reweighted to the target cell mix; also the target share with a reference cell."""
    total, covered = 0.0, 0
    for cell in np.unique(target_cells):
        n = int((target_cells == cell).sum())
        m = ref_cells == cell
        if m.any():
            total += n * float(ref_err[m].mean())
            covered += n
    return total / covered, covered / len(target_cells)


# ================================================================================================ loading
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path, keep: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            out[str(row["event_id"])] = {k: row.get(k) for k in keep}
    return out


FACTS = ("season", "week", "start_utc", "raw_margin", "sample_games", "is_fcs", "is_conf", "neutral")


def _num(v: Any) -> float:
    return math.nan if v is None else float(v)


def load() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import polars as pl

    paths = {k: DATA_ROOT / v[0] for k, v in FILES.items()}
    hashes = {k: _sha(p) for k, p in paths.items()}
    for k, (_, prefix) in FILES.items():
        if not hashes[k].startswith(prefix):
            raise SystemExit(f"{k}: sha256 {hashes[k][:16]} differs from the pinned {prefix}")
    rows: list[dict[str, Any]] = []

    cols = [
        "event_id", "season", "week", "eastern_date", "close_home_spread", "v5_mu", "v5_margin_sd",
        "v5_p_home_win", "v5_p_home_cover_cond", "v71_mu",
    ]  # fmt: skip
    facts = _jsonl(paths["prior_rows"], (*FACTS, "margin"))
    for b in pl.read_parquet(paths["baseline"], columns=cols).to_dicts():
        f = facts[str(b["event_id"])]
        if f["season"] > 2025:
            raise SystemExit("current-season row in a prior-season file")
        rows.append(
            {**f, "event_id": str(b["event_id"]), "eastern_date": b["eastern_date"],
             "hsl": _num(b["close_home_spread"]), "v5_mu": _num(b["v5_mu"]), "v5_sd": _num(b["v5_margin_sd"]),
             "v5_pw": _num(b["v5_p_home_win"]), "q": _num(b["v5_p_home_cover_cond"]),
             "v71_mu": _num(b["v71_mu"])}
        )  # fmt: skip

    npz = np.load(paths["scored_2026"], allow_pickle=True)
    ids = [str(e) for e in npz["event_id"]]
    facts26 = _jsonl(paths["rows_2026"], FACTS)
    keep = [i for i, e in enumerate(ids) if facts26[e]["start_utc"] < CUTOFF_2026]
    wanted = {ids[i] for i in keep}
    margins = {}
    with paths["rows_2026"].open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if str(r["event_id"]) in wanted:
                margins[str(r["event_id"])] = float(r["margin"])
    v5 = _jsonl(
        paths["v5_2026"], ("v5_mu", "v5_margin_sd", "v5_p_home_win", "v5_p_home_cover", "v5_p_away_cover")
    )
    ym, hsl, mu_a = npz["ym"], npz["hsl"], npz["mu_a"]
    eastern = ZoneInfo("America/New_York")
    for i in keep:
        e = ids[i]
        if abs(float(ym[i]) - margins[e]) > 1e-9:
            raise SystemExit(f"2026 outcome mismatch between stored files on {e}")
        x, f = v5[e], facts26[e]
        hc, ac = x.get("v5_p_home_cover"), x.get("v5_p_away_cover")
        kick = datetime.fromisoformat(f["start_utc"])
        rows.append(
            {**f, "event_id": e, "margin": margins[e],
             "eastern_date": kick.astimezone(eastern).date().isoformat(), "hsl": _num(hsl[i]),
             "v5_mu": _num(x["v5_mu"]), "v5_sd": _num(x["v5_margin_sd"]), "v5_pw": _num(x["v5_p_home_win"]),
             "q": math.nan if hc is None else hc / (hc + ac), "v71_mu": _num(mu_a[i])}
        )  # fmt: skip

    arr: dict[str, np.ndarray] = {}
    for key in ("season", "week", "sample_games"):
        arr[key] = np.array([int(r[key]) for r in rows])
    for key in ("margin", "raw_margin", "hsl", "v5_mu", "v5_sd", "v5_pw", "q", "v71_mu"):
        arr[key] = np.array([_num(r[key]) for r in rows])
    for key in ("is_fcs", "is_conf", "neutral"):
        arr[key] = np.array([bool(r[key]) for r in rows])
    arr["date"] = np.array([r["eastern_date"] for r in rows])
    arr["cluster"] = np.array([cluster_label(r["season"], r["week"], r["eastern_date"]) for r in rows])
    arr["early"] = np.array([is_early(r["week"], r["eastern_date"]) for r in rows])
    return arr, {"sha256": hashes, "n_2026_cohort": len(ids), "n_2026_kept": len(keep)}


def gates(a: Mapping[str, np.ndarray]) -> dict[str, Any]:
    lined = np.isfinite(a["q"]) & np.isfinite(a["hsl"])
    push = lined & (a["margin"] + a["hsl"] == 0)
    m = lined & ~push & np.isfinite(a["v71_mu"]) & (a["date"] <= "2022-09-17") & (a["season"] <= 2022)
    y = (a["margin"][m] + a["hsl"][m] > 0).astype(float)
    g1 = float(brier(a["q"][m], y).mean())
    ok = np.isfinite(a["v5_mu"])
    g2 = float(np.max(np.abs(a["v5_mu"][ok] - (V5_INTERCEPT + V5_SLOPE * a["raw_margin"][ok]))))
    g3 = {}
    for name, s in (("prior", a["season"] <= 2025), ("2026", a["season"] == 2026)):
        k = s & ok & np.isfinite(a["hsl"])
        g3[name] = float(np.corrcoef(a["v5_mu"][k], -a["hsl"][k])[0, 1])
    out = {"cover_brier_train": g1, "n_train": int(m.sum()), "max_abs_served_mean_gap": g2, "sign_corr": g3}
    out["pass"] = abs(g1 - 0.27456) <= 1e-5 and g2 <= 1e-4 and min(g3.values()) > 0
    return out


# ================================================================================================ NCAAF-5
def cover_study(a: Mapping[str, np.ndarray]) -> dict[str, Any]:
    lined = np.isfinite(a["q"]) & np.isfinite(a["hsl"]) & np.isfinite(a["margin"])
    use = lined & (a["margin"] + np.nan_to_num(a["hsl"]) != 0)
    y = (a["margin"] + np.nan_to_num(a["hsl"]) > 0).astype(float)
    q, season = a["q"], a["season"]
    preds = {name: np.full(len(q), np.nan) for name in ("raw", "half", *COVER_CANDIDATES)}
    ml = {name: np.full(len(q), np.nan) for name in ("raw", *COVER_CANDIDATES)}
    fits: dict[str, Any] = {}
    for test in (*TEST_SEASONS, 2026):
        train = use & (season < test) & (season <= 2025)
        tm = use & (season == test)
        s = fit_logit_slope(q[train], y[train])
        kc = fit_width_cover(q[train], y[train])
        resid = (season < test) & (season <= 2025) & np.isfinite(a["v5_mu"])
        kr = fit_width_resid(a["margin"][resid], a["v5_mu"][resid], a["v5_sd"][resid])
        _, inv = np.unique(a["cluster"][train], return_inverse=True)
        rng = np.random.default_rng(SEED)
        k = int(inv.max()) + 1
        boot = [
            fit_logit_slope(q[train], y[train], np.bincount(rng.integers(0, k, k), minlength=k)[inv])
            for _ in range(SLOPE_RESAMPLES)
        ]
        fits[str(test)] = {
            "n_train": int(train.sum()),
            "logit_s": s,
            "logit_s_ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            "width_cover_k": kc,
            "width_resid_k": kr,
        }
        preds["raw"][tm], preds["half"][tm] = q[tm], 0.5
        preds["logit"][tm] = logit_shrink(q[tm], s)
        preds["width_cover"][tm] = width_scale(q[tm], kc)
        preds["width_resid"][tm] = width_scale(q[tm], kr)
        # side check: the same SD multiplier applied to P(home win), as a real engine widening would
        pw = a["v5_pw"][tm]
        ml["raw"][tm] = pw
        ml["logit"][tm] = logit_shrink(pw, s)
        ml["width_cover"][tm] = width_scale(pw, kc)
        ml["width_resid"][tm] = width_scale(pw, kr)

    pools = {
        "primary_2023_2025": use & np.isin(season, PRIMARY_SEASONS),
        "secondary_2019_2025": use & np.isin(season, TEST_SEASONS),
        "2026_pre_cutoff": use & (season == 2026),
        "2026_weeks_1_4": use & (season == 2026) & a["early"],
        "primary_weeks_1_4": use & np.isin(season, PRIMARY_SEASONS) & a["early"],
        "primary_fbs_fbs": use & np.isin(season, PRIMARY_SEASONS) & ~a["is_fcs"],
    }
    out: dict[str, Any] = {"fits": fits, "pools": {}}
    for pool, m in pools.items():
        labels = a["date" if pool == "2026_weeks_1_4" else "cluster"][m]
        block: dict[str, Any] = {"n": int(m.sum()), "home_cover_rate": float(y[m].mean()), "arms": {}}
        for name, p in preds.items():
            pm, ym = p[m], y[m]
            inter, slope = calibration_line(pm, ym)
            fav, hit = np.maximum(pm, 1 - pm), np.where(pm >= 0.5, ym, 1 - ym)
            bins = []
            for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.7), (0.7, 1.01)):
                b = (fav >= lo) & (fav < hi)
                if b.any():
                    bins.append(
                        {"bin": f"{int(lo * 100)}-{min(100, int(hi * 100))}", "n": int(b.sum()),
                         "stated": float(fav[b].mean()), "hit": float(hit[b].mean())}
                    )  # fmt: skip
            arm: dict[str, Any] = {
                "brier": float(brier(pm, ym).mean()),
                "log_loss": float(log_loss(pm, ym).mean()),
                "cal_intercept": inter,
                "cal_slope": slope,
                "mean_dist_50": float(np.abs(pm - 0.5).mean()),
                "max_dist_50": float(np.abs(pm - 0.5).max()),
                "favoured_bins": bins,
            }
            for ref in ("raw", "half"):
                if name != ref:
                    arm[f"vs_{ref}"] = {
                        "brier": interval(brier(pm, ym) - brier(preds[ref][m], ym), labels, COVER_ALPHA),
                        "log_loss": interval(
                            log_loss(pm, ym) - log_loss(preds[ref][m], ym), labels, COVER_ALPHA
                        ),
                    }
                    arm[f"vs_{ref}_date_clusters"] = {
                        "brier": interval(brier(pm, ym) - brier(preds[ref][m], ym), a["date"][m], COVER_ALPHA)
                    }
            block["arms"][name] = arm
        win = (a["margin"][m] > 0).astype(float)
        block["moneyline_brier_if_applied"] = {n: float(brier(p[m], win).mean()) for n, p in ml.items()}
        # sensitivity: the served engine widens the SD from the actual line, the stored replay from the raw mean
        ratio = widen_factor(np.round(-a["raw_margin"][m] * 2) / 2) / widen_factor(a["hsl"][m])
        served = width_scale(q[m], 1 / ratio)
        block["raw_with_line_widening"] = {
            "brier": float(brier(served, y[m]).mean()),
            "log_loss": float(log_loss(served, y[m]).mean()),
            "share_games_changed": float(np.mean(np.abs(ratio - 1) > 1e-9)),
        }
        out["pools"][pool] = block
    out["verdicts"] = {
        c: cover_verdict(
            out["pools"]["primary_2023_2025"]["arms"][c], out["pools"]["2026_pre_cutoff"]["arms"][c]
        )
        for c in COVER_CANDIDATES
    }
    return out


# ================================================================================================ NCAAF-6a / 6b
def compression_table(a: Mapping[str, np.ndarray]) -> dict[str, Any]:
    preds = {"v5_raw": a["raw_margin"], "v52_served": a["v5_mu"], "v71": a["v71_mu"]}
    windows = {
        "2016_2025": a["season"] <= 2025,
        "2023_2025": np.isin(a["season"], PRIMARY_SEASONS),
        "2026_pre_cutoff": a["season"] == 2026,
    }
    out: dict[str, Any] = {}
    for model, p in preds.items():
        splits = {
            "all": np.ones(len(p), bool),
            "weeks_1_4": a["early"],
            "rest": ~a["early"],
            "fbs_fbs": ~a["is_fcs"],
            "fbs_fcs": a["is_fcs"],
            "fbs_fbs_weeks_1_4": ~a["is_fcs"] & a["early"],
            "fbs_fbs_rest": ~a["is_fcs"] & ~a["early"],
            "g_lt_3": a["sample_games"] < 3,
            "g_ge_3": a["sample_games"] >= 3,
        }
        for lo, hi in pairwise(MU_BANDS):
            splits[f"abs_pred_{int(lo)}_{'up' if math.isinf(hi) else int(hi)}"] = (np.abs(p) >= lo) & (
                np.abs(p) < hi
            )
        for window, w in windows.items():
            for split, s in splits.items():
                m = w & s & np.isfinite(p)
                block = slope_fit(a["margin"][m], p[m])
                if m.any():
                    sign = np.sign(p[m])
                    block["favoured_margin_pred"] = float(np.abs(p[m]).mean())
                    block["favoured_margin_actual"] = float((sign * a["margin"][m]).mean())
                out.setdefault(model, {}).setdefault(window, {})[split] = block
    return out


def stretch_study(a: Mapping[str, np.ndarray], key: str, first_season: int) -> dict[str, Any]:
    mu, y, season = a[key], a["margin"], a["season"]
    have = np.isfinite(mu)
    arms = ("served", "linear", *STRETCH_CANDIDATES)
    preds = {n: np.full(len(mu), np.nan) for n in arms}
    coefs: dict[str, Any] = {}
    for test in (*TEST_SEASONS, 2026):
        train = have & (season >= first_season) & (season < test) & (season <= 2025)
        tm = have & (season == test)
        preds["served"][tm] = mu[tm]
        for arm in ("linear", *STRETCH_CANDIDATES):
            beta = ols(design(arm, mu[train], a["sample_games"][train], a["is_fcs"][train]), y[train])
            preds[arm][tm] = design(arm, mu[tm], a["sample_games"][tm], a["is_fcs"][tm]) @ beta
            coefs.setdefault(str(test), {})[arm] = [float(v) for v in beta]
    pools: dict[str, np.ndarray] = {}
    for name, w in (("primary", np.isin(season, PRIMARY_SEASONS)), ("secondary", np.isin(season, TEST_SEASONS)),
                    ("2026", season == 2026)):  # fmt: skip
        pools[f"{name}_all"] = have & w
        pools[f"{name}_fbs_fbs"] = have & w & ~a["is_fcs"]
        pools[f"{name}_weeks_1_4"] = have & w & a["early"]
        pools[f"{name}_g_lt_3"] = have & w & (a["sample_games"] < 3)
    out: dict[str, Any] = {"coefficients": coefs, "pools": {}}
    for pool, m in pools.items():
        labels = a["date" if pool == "2026_weeks_1_4" else "cluster"][m]
        block: dict[str, Any] = {"n": int(m.sum()), "arms": {}}
        for n in arms:
            err = y[m] - preds[n][m]
            arm: dict[str, Any] = {
                "mae": float(np.abs(err).mean()),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "bias": float(err.mean()),
                "winner_rate": float(np.mean(np.sign(preds[n][m]) == np.sign(y[m]))),
                "slope": slope_fit(y[m], preds[n][m]).get("slope"),
            }
            for ref in ("served", "linear"):
                if n not in ("served", ref):
                    other = y[m] - preds[ref][m]
                    arm[f"vs_{ref}"] = {
                        "mae": interval(np.abs(err) - np.abs(other), labels, STRETCH_ALPHA),
                        "mae_date_clusters": interval(
                            np.abs(err) - np.abs(other), a["date"][m], STRETCH_ALPHA
                        ),
                        "rmse_diff": float(np.sqrt(np.mean(err**2)) - np.sqrt(np.mean(other**2))),
                    }
            block["arms"][n] = arm
        out["pools"][pool] = block
    verdicts = {}
    for c in STRETCH_CANDIDATES:
        p = out["pools"]["primary_all"]["arms"][c]
        ok = all(
            p[f"vs_{r}"]["mae"]["ci_bonf"][1] < 0 and p[f"vs_{r}"]["rmse_diff"] < 0
            for r in ("served", "linear")
        )
        ok = ok and out["pools"]["2026_weeks_1_4"]["arms"][c]["vs_served"]["mae"]["diff"] <= 0
        verdicts[c] = "supported" if ok else "not supported"
    out["verdicts"] = verdicts
    return out


# ================================================================================================ NCAAF-6c
def early_stats(a: Mapping[str, np.ndarray], m: np.ndarray, key: str) -> dict[str, float]:
    y, mu = a["margin"][m], a[key][m]
    err = y - mu
    neutral = a["neutral"][m]
    return {
        "n": int(m.sum()),
        **decompose(y, mu),
        "slope": slope_fit(y, mu)["slope"],
        "bias": float(err.mean()),
        "bias_home_site": float(err[~neutral].mean()),
        "bias_neutral": float(err[neutral].mean()) if neutral.any() else math.nan,
        "sd_actual": float(y.std(ddof=1)),
        "sd_pred": float(mu.std(ddof=1)),
        "share_fcs": float(a["is_fcs"][m].mean()),
        "share_fbs_nonconf": float((~a["is_fcs"][m] & ~a["is_conf"][m]).mean()),
    }


def early_diagnosis(a: Mapping[str, np.ndarray], key: str, ref_seasons: Sequence[int]) -> dict[str, Any]:
    have = np.isfinite(a[key]) & a["early"]
    per = {s: early_stats(a, have & (a["season"] == s), key) for s in ref_seasons}
    now_mask = have & (a["season"] == 2026)
    now = early_stats(a, now_mask, key)
    table = {}
    for stat in now:
        if stat == "n":
            continue
        ref = [per[s][stat] for s in ref_seasons]
        ref = [v for v in ref if math.isfinite(v)]
        lo, hi = prediction_interval(ref)
        table[stat] = {
            "y2026": now[stat], "ref_mean": float(np.mean(ref)), "ref_min": min(ref), "ref_max": max(ref),
            "pi95": [lo, hi], "unusual": bool(now[stat] < lo or now[stat] > hi),
        }  # fmt: skip
    excess = now["mae"] - table["mae"]["ref_mean"]
    ref_mask = have & np.isin(a["season"], ref_seasons)
    cells = cell_keys(a[key], a["is_fcs"], a["is_conf"])
    ref_err = np.abs(a["margin"] - a[key])[ref_mask]
    rw, covered = reweighted_mae(ref_err, cells[ref_mask], cells[now_mask])
    comp = rw - float(ref_err.mean())
    calls = {
        "bias": cause_call(now["g_bias"] - table["g_bias"]["ref_mean"], excess, table["g_bias"]["unusual"]),
        "compression": cause_call(
            now["g_slope"] - table["g_slope"]["ref_mean"], excess, table["g_slope"]["unusual"]
        ),
        "scatter": cause_call(
            now["r_scatter"] - table["r_scatter"]["ref_mean"], excess, table["r_scatter"]["unusual"]
        ),
        "composition": cause_call(comp, excess, None),
    }
    return {
        "n_2026": now["n"], "excess": excess, "excess_unusual": table["mae"]["unusual"], "stats": table,
        "composition_delta": comp, "composition_covered_share": covered, "calls": calls,
        "per_season_mae": {str(s): per[s]["mae"] for s in ref_seasons},
        "per_season_slope": {str(s): per[s]["slope"] for s in ref_seasons},
    }  # fmt: skip


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if not math.isfinite(obj) else round(float(obj), 6)
    if isinstance(obj, (np.integer, np.bool_)):
        return obj.item()
    return obj


def _below_normal_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gates-only", action="store_true")
    args = parser.parse_args()
    _below_normal_priority()
    a, audit = load()
    g = gates(a)
    print(json.dumps(_clean({"audit": {k: v for k, v in audit.items() if k != "sha256"}, "gates": g})))
    if not g["pass"]:
        return 1
    if args.gates_only:
        return 0
    result = {
        "pin": "outputs/ncaaf/spread_261204/PIN.md",
        "audit": audit,
        "gates": g,
        "ncaaf5": cover_study(a),
        "ncaaf6a": compression_table(a),
        "ncaaf6b": {"v52": stretch_study(a, "v5_mu", 2016), "v71": stretch_study(a, "v71_mu", 2017)},
        "ncaaf6c": {
            "v71_vs_2017_2025": early_diagnosis(a, "v71_mu", REF_SEASONS),
            "v71_vs_2023_2025": early_diagnosis(a, "v71_mu", PRIMARY_SEASONS),
            "v52_vs_2017_2025": early_diagnosis(a, "v5_mu", REF_SEASONS),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(_clean(result), indent=1) + "\n", encoding="utf-8")
    print("written", OUT / "result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
