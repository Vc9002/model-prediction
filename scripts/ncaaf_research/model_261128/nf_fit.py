"""Ablation study and model selection on 2024 validation (quick 261128-64i, T2 part b-1).

    python nf_fit.py ablate        run every pinned arm in the fixed order (checkpoints in cache/arms), write
                                   outputs/ncaaf/model_261128/ablations.json and ablations.md
    python nf_fit.py render        rewrite ablations.md from ablations.json
    python nf_fit.py determinism   recompute a sample of arms in this fresh process (no checkpoint) and compare with ==

Fit seasons 2017-2023 (2016 is the rating burn-in), selection on 2024 only. Seasons 2025 and 2026 are never read:
the metric layer, ``nf_lines`` and the v5 replay parser all refuse or drop them before any outcome is kept.
The spec pin and the 2025/2026 predictions are NOT part of this file's b-1 commands (part b-2).

Arm order, keep rules and every other choice are written into ``DECLARED`` (copied into ablations.json) before the
first arm runs; nothing is chosen after a result is seen.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from dataclasses import dataclass, replace
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common  # noqa: F401  (sets OPENBLAS_NUM_THREADS before numpy loads)
import numpy as np
from nf_calib import KINDS, Calibrator, baseline_check, fit_calibrator, select_calibrator_strict
from nf_common import (
    CACHE,
    OUT,
    REPO,
    SEALED_SEASONS,
    canonical_sha256,
    clean,
    guard_seasons,
    read_json,
    write_json,
)
from nf_elo import EloParams, walk
from nf_eval import SUBSET_DEFINITIONS, _expected_calibration_error, score_rows
from nf_frame import MANIFEST, Game, load_frame
from nf_lines import Close, load_closes
from nf_model import (
    CAL_SUFFIX,
    K_MAX,
    KEY_OFFSET,
    T_MAX,
    FeatureEngine,
    Fit,
    ModelConfig,
    PipelineResult,
    Point,
    chronological,
    fit_pipeline,
    margin_pmf_matrix,
    point_covariates,
    total_pmf_matrix,
    universe_games,
)
from nf_ratings import RatingConfig

FIT_SEASONS = tuple(range(2017, 2024))
VAL = 2024
SCORE_SEASONS = tuple(range(2017, 2025))
N_VAL = 919  # T1 / T2a: evaluation-universe games of 2024
N_LINED = 875  # T1's definition: ESPN close with a spread line
SUBSETS_REPORT = ["all", "FBS-FBS", "FBS-FCS", "early", "late_FBS-FBS", "postseason", "lined"]
TIER_EDGES = (45.0, 52.0, 59.0, 66.0)  # projected-total tiers (the loss report's line tiers)
THRESHOLDS = {"margin": 0.02, "total": 0.02, "ml_ll": 0.0005, "d3": 0.0005}
REPLAY = REPO / "data" / "research" / "ncaaf_v7_work" / "v5_replay_rows.jsonl"
TRACER = OUT / "tracer_elo_2024.json"
ARMS_DIR = CACHE / "arms"
CHECKPOINT_MODULES = (
    "nf_common",
    "nf_frame",
    "nf_elo",
    "nf_eval",
    "nf_ratings",
    "nf_model",
    "nf_calib",
    "nf_lines",
    "nf_fit",
)

# ================================================================================================ declared rules
# (id, metric kind, [(arm id, {"r": RatingConfig changes, "m": ModelConfig changes})]) in the plan's fixed order.
STEPS: list[tuple[str, str, list[tuple[str, dict[str, dict[str, Any]]]]]] = [
    ("M1", "margin", [("M1_class_intercepts", {"r": {"class_intercepts": True}})]),
    (
        "M2",
        "margin",
        [
            (f"M2_kappa{k}_lambda{int(lam)}", {"r": {"kappa": k, "lambda_p": lam}})
            for k in (0.6, 0.8)
            for lam in (2.0, 4.0, 8.0)
        ],
    ),
    (
        "M3",
        "margin",
        [(f"M3_halflife{int(h)}", {"r": {"half_life": h}}) for h in (45.0, 90.0)],
    ),
    (
        "M4",
        "margin",
        [
            ("M4_cap_hard28", {"r": {"cap": ("hard", 28.0)}}),
            ("M4_cap_soft35", {"r": {"cap": ("soft", 35.0)}}),
        ],
    ),
    ("M5", "margin", [("M5_efficiency", {"m": {"m_eff": True}})]),
    ("M6", "margin", [("M6_garbage_filtered", {"r": {"garbage": True}})]),
    ("M7", "margin", [("M7_turnover", {"m": {"m_to": True}})]),
    (
        "M8",
        "margin",
        [
            ("M8_fcs_block_k1", {"m": {"fcs_block": True, "fcs_k": 1}}),
            ("M8_fcs_block_k2", {"m": {"fcs_block": True, "fcs_k": 2}}),
        ],
    ),
    ("M9", "margin", [("M9_thin_sample", {"m": {"thin": True}})]),
    ("M10", "margin", [("M10_home_adaptive", {"m": {"home_adaptive": True}})]),
    ("M11", "margin", [("M11_exclude_fcs_fcs", {"r": {"exclude_fcs_fcs": True}})]),
    ("T1", "total", [("T1_pace_efficiency", {"m": {"t_pace": True}})]),
    (
        "T2",
        "total",
        [(f"T2_level_{int(s)}season", {"m": {"t_level": s}}) for s in (1.0, 2.0)],
    ),
    ("T3", "total", [("T3_median_l1", {"m": {"total_loss": "l1"}})]),
    ("D1", "ml_ll", [("D1_student_t_cond_scale", {"m": {"dist_family": "t", "cond_scale": True}})]),
    ("D2", "ml_ll", [("D2_key_numbers", {"m": {"key_numbers": True}})]),
]

DECLARED: dict[str, Any] = {
    "written_before_any_arm_ran": True,
    "splits": {"burn_in": [2016], "fit": [2017, 2023], "selection": 2024, "never_read": list(SEALED_SEASONS)},
    "selection_rows": f"all {N_VAL} evaluation-universe games of 2024, identical in every arm (asserted)",
    "selection_metrics": {
        "M": "margin MAE (all)",
        "T": "total MAE (all)",
        "D1_D2": "moneyline log loss of the raw P(home win) (all, decided games)",
        "D3": "week-fold cross-fitted log loss per head (none / Platt / beta / isotonic)",
    },
    "keep_rule": {
        "M_T": "keep an arm, or the best value of its grid, only if it lowers the head metric by >= 0.02 points",
        "D": "keep only if it lowers log loss by >= 0.0005",
        "otherwise": "the simpler setting (the running best) stays; ties go to the earlier grid value",
        "comparison": "each arm against the running best as of the start of its step",
    },
    "half_life_rule": (
        "RatingConfig.prior_by_mean_weight=True: lambda_p and lambda_to (not lambda_g) are multiplied by the mean "
        "recency weight of the rows of each group solve, season-final solves included; admitted rows only; no second "
        "rule is tried; unscaled half-life arms are not re-run (T2a smoke: unscaled hl45 margin MAE 14.078 vs 12.910)"
    ),
    "lined_definition": f"ESPN close with a spread line (T1 definition, {N_LINED} games in 2024)",
    "d3_folds": "ISO (year, week) of the ET date (296 frame games have no week field)",
    "d3_heads": "moneyline P(home win); cover = home cover no-push at the close spread; over = over no-push at the close total",
    "d3_after": "out-of-fold (cross-fitted) numbers; in-sample fit labelled separately",
    "d3_strict_rule": (
        "STRICT (orchestrator decision 2026-11-28): a chosen non-none calibrator must beat BOTH the cross-fitted "
        "base rate and ln 2 in cross-fit log loss, else it is rejected and the head gets none (never the next-best "
        "kind); none is never rejected, the raw probability stays primary"
    ),
    "anchor": "B0 must reproduce T2a smoke: margin MAE 12.910, total MAE 12.733, lined margin 12.857 vs close 11.912",
    "tripwire": "selected model lined margin MAE below the close's margin MAE = LEAK-SUSPECT, hard stop",
    "q4_seasons": [2021, 2022, 2023, 2024],
    "order": [s[0] for s in STEPS] + ["D3"],
    "close_role": "reference row only, never a success criterion; closes enter only as the D3 contract threshold",
    "v1_cfbd_priors": "decision recorded in ablations.json after the pinned arms (see variants)",
}


# Prior verdicts from the wave-1 inventory (scratchpad ncaaf_wave1/inventory.md section 1; sources
# FEATURE_INVENTORY_261127.md, ncaaf_improvement_phase1_261127.md, ncaaf_forward_accuracy_261127.md), copied verbatim
# in substance next to the arms that re-test them in the new architecture. They are context, never a selection input.
PRIOR_VERDICTS: dict[str, dict[str, str]] = {
    "M1_class_intercepts": {
        "inventory_item": "class offsets and home term (opponent-adjusted ridge)",
        "verdict": "ALREADY BUILT in v7/v7.1",
    },
    "M2": {
        "inventory_item": "EB prior shrink / season-to-season prior",
        "verdict": "ALREADY BUILT in v7/v7.1",
    },
    "M3": {
        "inventory_item": "V1 recency {15,30,90} and recency half-life {none,45d}",
        "verdict": "{none,45d} already in v7/v7.1; V1 {15,30,90} did not pass the validation screen (NO-IMPROVEMENT); "
        "v6.1 days-90 level tracker DEAD (cuts over lean, no error gain)",
    },
    "M4": {
        "inventory_item": "V2 margin cap {21,28,35}",
        "verdict": "DEAD on the locked holdout (margin MAE 12.2947 vs 12.2919); forward +0.037 MAE PROVISIONAL, half a mean shift",
    },
    "M5": {
        "inventory_item": "efficiency metrics (success rate, YPP, explosive rate, pts/drive, plays)",
        "verdict": "ALREADY BUILT in v7/v7.1",
    },
    "M6": {
        "inventory_item": "garbage-time filter / V2 garbage-filtered points",
        "verdict": "ALREADY BUILT in v7/v7.1; V2 variant DEAD on the locked holdout",
    },
    "M7": {
        "inventory_item": "N4 luck (fumble recovery, turnover margin, one-score vs Pythagorean)",
        "verdict": "DEAD: holdout 12.2906 vs 12.2919, +0.0013 [-0.017, 0.020]",
    },
    "M8": {
        "inventory_item": "V4 FCS tier; structural rules FBS-vs-FCS",
        "verdict": "V4 did not pass the validation screen (NO-IMPROVEMENT); structural FBS-vs-FCS rule NO-GO (0 of 16 GO)",
    },
    "M9": {"inventory_item": "thin-sample interactions", "verdict": "no prior verdict in the inventory"},
    "M10": {
        "inventory_item": "V3 per-team home edge",
        "verdict": "did not pass the validation screen (NO-IMPROVEMENT); a season-varying league home edge was not listed",
    },
    "M11": {
        "inventory_item": "backfill of FCS-vs-FCS history (groups 80/81)",
        "verdict": "accepted by waiver (fcs-append rule ACCEPT, Brier delta -0.00062 n.s.); the earlier v5 test "
        "(cfb_v5_history_impact) REJECTED it on Brier +0.0011",
    },
    "T1": {
        "inventory_item": "V7 multiplicative total (plays x pts/drive)",
        "verdict": "failed the validation screen; forward total MAE +0.115 vs v7.1 (first read), WEAK POSITIVE (about 1% of MAE)",
    },
    "T2": {
        "inventory_item": "recent scoring level tracker (cfb_total_level_tracker; v6.1 days-90)",
        "verdict": "v6.1 DEAD: cuts over lean, no error gain",
    },
    "T3": {
        "inventory_item": "median target for a skewed total (loss-report question Q3)",
        "verdict": "no prior verdict in the inventory",
    },
    "D1": {
        "inventory_item": "SD model on |mu|, total, early, FCS",
        "verdict": "listed as buildable, untested",
    },
    "D2": {"inventory_item": "keyed margin pmf (3, 7)", "verdict": "listed as buildable, untested"},
    "D3": {
        "inventory_item": "V6 beta calibration of cover/over probabilities",
        "verdict": "IMPROVES-MODEL-PROVISIONAL (cover Brier +0.0086 holdout, +0.0161 forward; Holm 0.031 over 31): "
        "calibration only, v7.1 probabilities carry no information beyond the close",
    },
}


# ================================================================================================ plumbing
def code_sha() -> str:
    """Newline-normalised sha of the modules that decide an arm's numbers (checkpoint identity)."""
    h = hashlib.sha256()
    for name in CHECKPOINT_MODULES:
        text = (HERE / f"{name}.py").read_text(encoding="utf-8").replace("\r\n", "\n")
        h.update(name.encode())
        h.update(text.encode())
    return h.hexdigest()


def log(msg: str) -> None:
    print(msg, flush=True)


class Engines:
    """One FeatureEngine per distinct RatingConfig; at most three are kept alive (host memory)."""

    def __init__(self, frame: Any) -> None:
        self.frame = frame
        self._cache: dict[str, FeatureEngine] = {}

    def get(self, rc: RatingConfig) -> FeatureEngine:
        key = canonical_sha256(rc.key())
        if key in self._cache:
            self._cache[key] = self._cache.pop(key)
            return self._cache[key]
        while len(self._cache) >= 3:
            self._cache.pop(next(iter(self._cache)))
            gc.collect()
        self._cache[key] = FeatureEngine(self.frame, rc)
        return self._cache[key]


@dataclass
class Bundle:
    res: PipelineResult
    games: list[Game]  # 2017-2024 evaluation-universe games, chronological, with a point prediction
    pts: list[Point]
    margin: np.ndarray
    total: np.ndarray
    season: np.ndarray
    mu_m: np.ndarray
    mu_t: np.ndarray
    mpmf: np.ndarray
    tpmf: np.ndarray
    p_home: np.ndarray


def make_bundle(frame: Any, engine: FeatureEngine, mcfg: ModelConfig, fit_seasons: tuple[int, ...]) -> Bundle:
    last = max(VAL, max(fit_seasons))
    predict = (2016, *range(2017, last + 1))
    res = fit_pipeline(engine, mcfg, fit_seasons=fit_seasons, predict_seasons=predict)
    games = [
        g
        for g in chronological(universe_games(frame, SCORE_SEASONS))
        if g.event_id in res.points and g.season <= VAL
    ]
    pts = [res.points[g.event_id] for g in games]
    d = res.fit.dist
    cov = [point_covariates(p, d.cond_scale) for p in pts]
    mu_m = np.array([p.mu_margin for p in pts])
    mu_t = np.array([p.mu_total for p in pts])
    s_m = np.exp(np.array([c[0] for c in cov]) @ np.array(d.gamma_margin))
    s_t = np.exp(np.array([c[1] for c in cov]) @ np.array(d.gamma_total))
    mpmf = margin_pmf_matrix(mu_m, s_m, d.family, d.nu_margin, d.key_mult)
    tpmf = total_pmf_matrix(mu_t, s_t, d.family, d.nu_total)
    return Bundle(
        res,
        games,
        pts,
        np.array([g.home_score - g.away_score for g in games], dtype=float),  # type: ignore[operator]
        np.array([g.total for g in games], dtype=float),
        np.array([g.season for g in games]),
        mu_m,
        mu_t,
        mpmf,
        tpmf,
        mpmf[:, KEY_OFFSET + 1 :].sum(axis=1),
    )


def contract_arrays(b: Bundle, closes: dict[str, Close]) -> dict[str, dict[str, np.ndarray]]:
    """No-push cover and over probabilities at the close lines with their 0/1 outcomes (pushes dropped).

    cover: home side, wins when margin + L > 0 (L = the home spread line), pushes at 0.
    over: wins when total > line, pushes at equality (the ledger convention).
    """
    k_m = np.arange(-K_MAX, K_MAX + 1, dtype=float)
    k_t = np.arange(0, T_MAX + 1, dtype=float)
    out: dict[str, dict[str, np.ndarray]] = {}
    for head in ("cover", "over"):
        idx, line = [], []
        for i, g in enumerate(b.games):
            c = closes.get(g.event_id)
            v = None if c is None else (c.home_spread_line if head == "cover" else c.total_line)
            if v is not None:
                idx.append(i)
                line.append(v)
        ix, ln = np.array(idx, dtype=int), np.array(line)
        if head == "cover":
            win = (b.mpmf[ix] * ((k_m[None, :] + ln[:, None]) > 1e-9)).sum(axis=1)
            push = (b.mpmf[ix] * (np.abs(k_m[None, :] + ln[:, None]) <= 1e-9)).sum(axis=1)
            diff = b.margin[ix] + ln
        else:
            win = (b.tpmf[ix] * (k_t[None, :] > ln[:, None] + 1e-9)).sum(axis=1)
            push = (b.tpmf[ix] * (np.abs(k_t[None, :] - ln[:, None]) <= 1e-9)).sum(axis=1)
            diff = b.total[ix] - ln
        nopush = np.where(push < 1.0, win / np.maximum(1.0 - push, 1e-12), 0.5)
        keep = np.abs(diff) > 1e-9
        out[head] = {
            "idx": ix[keep],
            "p": nopush[keep],
            "y": (diff[keep] > 0).astype(float),
            "season": b.season[ix[keep]],
            "line": ln[keep],
        }
    return out


def slope_se(p: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    """Slope of a logistic regression of y on logit(p) and its Wald standard error."""
    if len(p) < 10 or y.min() == y.max():
        return None, None
    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    design = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    hess = np.eye(2)
    for _ in range(50):
        mu = 1.0 / (1.0 + np.exp(-design @ beta))
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        hess = design.T @ (design * w[:, None])
        step = np.linalg.solve(hess, design.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    se = float(np.sqrt(np.linalg.inv(hess)[1, 1]))
    return float(beta[1]), se


def prob_block(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    n = len(p)
    if n == 0:
        return {"n": 0}
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    slope, se = slope_se(pc, y)
    return {
        "n": n,
        "mean_p": float(p.mean()),
        "rate": float(y.mean()),
        "brier": float(((p - y) ** 2).mean()),
        "log_loss": float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()),
        "slope": slope,
        "slope_se": se,
        "ece": _expected_calibration_error(pc, y),
    }


def build_rows(b: Bundle, closes: dict[str, Close], season: int) -> list[dict[str, Any]]:
    rows = []
    for i, g in enumerate(b.games):
        if g.season != season:
            continue
        c = closes.get(g.event_id)
        rows.append(
            {
                "event_id": g.event_id,
                "season": g.season,
                "game_class": g.game_class,
                "min_gp": b.pts[i].min_gp,
                "week": g.week,
                "postseason": g.postseason,
                "lined": bool(c is not None and c.home_spread_line is not None),
                "margin": b.margin[i],
                "total": b.total[i],
                "proj_margin": b.mu_m[i],
                "proj_total": b.mu_t[i],
                "p_home": float(b.p_home[i]),
            }
        )
    return rows


def vs_close_block(rows: list[dict[str, Any]], closes: dict[str, Close]) -> dict[str, Any]:
    """Model against the ESPN close on identical rows (reference only)."""
    sp = [r for r in rows if r["event_id"] in closes and closes[r["event_id"]].home_spread_line is not None]
    lm = np.array([r["margin"] for r in sp])
    close_m = np.array([-closes[r["event_id"]].home_spread_line for r in sp])  # type: ignore[operator]
    pm = np.array([r["proj_margin"] for r in sp])
    tl = [r for r in rows if r["event_id"] in closes and closes[r["event_id"]].total_line is not None]
    tt = np.array([r["total"] for r in tl])
    tline = np.array([closes[r["event_id"]].total_line for r in tl])
    pt = np.array([r["proj_total"] for r in tl])
    non_push = np.abs(tt - tline) > 1e-9
    return {
        "lined_margin": {
            "n": len(sp),
            "model_mae": float(np.abs(lm - pm).mean()),
            "close_mae": float(np.abs(lm - close_m).mean()),
            "model_minus_close_mean": float((pm - close_m).mean()),
        },
        "lined_total": {
            "n": len(tl),
            "model_mae": float(np.abs(tt - pt).mean()),
            "close_mae": float(np.abs(tt - tline).mean()),
            "model_over_lean_share": float((pt > tline).mean()),
            "realised_over_share_nonpush": float((tt[non_push] > tline[non_push]).mean()),
            "model_minus_close_mean": float((pt - tline).mean()),
            "close_bias_actual_minus_close": float((tt - tline).mean()),
        },
    }


def tier_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    edges = (-math.inf, *TIER_EDGES, math.inf)
    for lo, hi in pairwise(edges):
        sel = [r for r in rows if lo <= r["proj_total"] < hi]
        if lo == -math.inf:
            name = f"<{int(hi)}"
        elif hi == math.inf:
            name = f"{int(lo)}+"
        else:
            name = f"{int(lo)}-{int(hi)}"
        if sel:
            err = np.array([r["total"] - r["proj_total"] for r in sel])
            out[name] = {"n": len(sel), "bias": float(err.mean()), "mae": float(np.abs(err).mean())}
        else:
            out[name] = {"n": 0}
    return out


def arm_metrics(b: Bundle, closes: dict[str, Close]) -> dict[str, Any]:
    guard_seasons(sorted({int(s) for s in b.season}), None)
    rows = build_rows(b, closes, VAL)
    if len(rows) != N_VAL:
        raise RuntimeError(f"2024 row set changed: {len(rows)} != {N_VAL}")
    metrics = score_rows(rows, subsets=SUBSETS_REPORT)
    if metrics["lined"]["n"] != N_LINED:
        raise RuntimeError(f"lined set changed: {metrics['lined']['n']} != {N_LINED}")
    ca = contract_arrays(b, closes)
    by_season: dict[str, Any] = {}
    for s in SCORE_SEASONS:
        by_season[str(s)] = {
            head: prob_block(ca[head]["p"][ca[head]["season"] == s], ca[head]["y"][ca[head]["season"] == s])
            for head in ("cover", "over")
        }
    h, d = b.res.fit.heads, b.res.fit.dist
    return {
        "n_rows": len(rows),
        "event_id_sha": canonical_sha256(sorted(r["event_id"] for r in rows)),
        # per-game absolute errors in row order (paired standard errors of step gains); kept in the checkpoint, moved
        # out of the arm record by Runner.arm so ablations.json carries only the summaries
        "per_game": {
            "event_ids": [r["event_id"] for r in rows],
            "margin_abs_err": [abs(float(r["margin"]) - float(r["proj_margin"])) for r in rows],
            "total_abs_err": [abs(float(r["total"]) - float(r["proj_total"])) for r in rows],
        },
        "metrics": metrics,
        "vs_close": vs_close_block(rows, closes),
        "total_tiers": tier_block(rows),
        "contract_calibration_by_season": by_season,
        "contract_calibration_2024": by_season[str(VAL)],
        "heads": {
            "margin": dict(zip(h.margin_names, h.beta_margin, strict=True)),
            "total": dict(zip(h.total_names, h.beta_total, strict=True)),
            "n_fit_margin": h.n_margin,
            "n_fit_total": h.n_total,
        },
        "dist": {
            "family": d.family,
            "nu_margin": d.nu_margin,
            "nu_total": d.nu_total,
            "gamma_margin": d.gamma_margin,
            "gamma_total": d.gamma_total,
            "key_mult": None if not d.key_mult else {str(k): v for k, v in d.key_mult.items()},
        },
        "fit_sha": b.res.fit.sha(),
    }


class Runner:
    def __init__(self, frame: Any, closes: dict[str, Close], lines_sha: str, snap_sha: str) -> None:
        self.frame, self.closes, self.lines_sha, self.snap_sha = frame, closes, lines_sha, snap_sha
        self.engines = Engines(frame)
        self.code = code_sha()
        self.pergame: dict[
            str, dict[str, Any]
        ] = {}  # arm id -> per-game absolute errors (not written to the JSON)
        ARMS_DIR.mkdir(parents=True, exist_ok=True)

    def key(self, rc: RatingConfig, mc: ModelConfig, fit: tuple[int, ...]) -> str:
        return canonical_sha256(
            {
                "snapshot": self.snap_sha,
                "code": self.code,
                "closes": self.lines_sha,
                "rating": rc.key(),
                "model": mc.key(),
                "fit": list(fit),
            }
        )

    def bundle(self, rc: RatingConfig, mc: ModelConfig, fit: tuple[int, ...] = FIT_SEASONS) -> Bundle:
        return make_bundle(self.frame, self.engines.get(rc), mc, fit)

    def arm(
        self,
        arm_id: str,
        group: str,
        rc: RatingConfig,
        mc: ModelConfig,
        fit: tuple[int, ...] = FIT_SEASONS,
        use_checkpoint: bool = True,
    ) -> dict[str, Any]:
        key = self.key(rc, mc, fit)
        path = ARMS_DIR / f"{arm_id}.json"
        if use_checkpoint and path.exists():
            saved = read_json(path)
            if saved.get("checkpoint_key") == key and "per_game" in saved:
                log(f"[{arm_id}] checkpoint reused")
                self.pergame[arm_id] = saved.pop("per_game")
                return saved
        b = self.bundle(rc, mc, fit)
        res = {
            "arm": arm_id,
            "group": group,
            "rating_config": rc.key(),
            "model_config": mc.key(),
            "fit_seasons": list(fit),
            **arm_metrics(b, self.closes),
            "checkpoint_key": key,
        }
        if use_checkpoint:
            write_json(path, res)
        self.pergame[arm_id] = res.pop("per_game")
        m = res["metrics"]["all"]
        log(
            f"[{arm_id}] margin MAE {m['margin_mae']:.3f} total MAE {m['total_mae']:.3f} "
            f"LL {m['log_loss']:.4f} winner {m['winner_pct']:.3f}"
        )
        return res


def metric_of(res: dict[str, Any], kind: str) -> float:
    m = res["metrics"]["all"]
    return float({"margin": m["margin_mae"], "total": m["total_mae"], "ml_ll": m["log_loss"]}[kind])


PAIRED_SEED = 261128
PAIRED_BOOT = 4000


def paired_gain(before: dict[str, Any], after: dict[str, Any], key: str) -> dict[str, Any]:
    """Paired game-level gain in mean absolute error (before minus after; positive = ``after`` is better).

    Both arms score the identical 2024 rows (event ids asserted equal). The standard error is that of the mean of the
    per-game paired differences and a seeded game-level bootstrap interval is given beside it. Neither accounts for
    the correlation of games within a week, so both are a little optimistic, and neither corrects for the 34 arms
    that were examined: the interval says how noisy the gain is on these rows, not that the choice generalises.
    """
    if before["event_ids"] != after["event_ids"]:
        raise RuntimeError("paired arms cover different games")
    d = np.array(before[key]) - np.array(after[key])
    n = len(d)
    rng = np.random.default_rng(PAIRED_SEED)
    boots = d[rng.integers(0, n, size=(PAIRED_BOOT, n))].mean(axis=1)
    se = float(d.std(ddof=1) / math.sqrt(n))
    return {
        "n": n,
        "gain": float(d.mean()),
        "se": se,
        "z": float(d.mean() / se) if se > 0 else None,
        "bootstrap_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "share_games_improved": float((d > 0).mean()),
        "share_games_worse": float((d < 0).mean()),
    }


def config_diff(rc: RatingConfig, mc: ModelConfig) -> dict[str, Any]:
    base_r, base_m = RatingConfig().key(), ModelConfig().key()
    out = {k: v for k, v in rc.key().items() if v != base_r[k]}
    out.update({k: v for k, v in mc.key().items() if v != base_m[k]})
    return out


# ================================================================================================ calibration (D3)
def iso_fold(et: str) -> int:
    iso = date.fromisoformat(et).isocalendar()
    return iso[0] * 100 + iso[1]


def crossfit(kind: str, p: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    pred = np.empty(len(p))
    for f in sorted(set(folds.tolist())):
        test = folds == f
        cal = fit_calibrator(kind, p[~test], y[~test]) if (~test).any() else Calibrator("none")
        pred[test] = cal.apply(p[test])
    return pred


def d3_stage(b: Bundle, closes: dict[str, Close]) -> tuple[dict[str, Calibrator], dict[str, Any]]:
    ca = contract_arrays(b, closes)
    val = b.season == VAL
    heads: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    decided = val & (b.margin != 0)
    heads["ml"] = (
        b.p_home[decided],
        (b.margin[decided] > 0).astype(float),
        np.array([iso_fold(g.et) for g, d in zip(b.games, decided, strict=True) if d]),
    )
    for head in ("cover", "over"):
        sel = ca[head]["season"] == VAL
        idx = ca[head]["idx"][sel]
        heads[head] = (
            ca[head]["p"][sel],
            ca[head]["y"][sel],
            np.array([iso_fold(b.games[i].et) for i in idx]),
        )
    cals: dict[str, Calibrator] = {}
    report: dict[str, Any] = {}
    for name, (p, y, folds) in heads.items():
        cal, sel_report = select_calibrator_strict(p, y, folds, KINDS, THRESHOLDS["d3"])
        cals[name] = cal
        raw_check = baseline_check(
            sel_report["cross_fit_log_loss"]["none"], sel_report["constant_cross_fit_log_loss"]
        )
        kind_blocks = {}
        for kind in KINDS:
            kind_blocks[kind] = prob_block(crossfit(kind, p, y, folds), y)
        report[name] = {
            "n": len(p),
            "n_folds": len(set(folds.tolist())),
            "selection": sel_report,
            "chosen": cal.kind,
            "calibrator": cal.to_dict(),
            "calibrator_bound_hits": cal.bound_hits(),
            "strict_rejected": sel_report["strict_rejected"],
            "raw_baseline_check": raw_check,
            "raw_beats_constant": raw_check["beats_constant"],
            "chosen_beats_constant": sel_report["beats_constant"],
            "chosen_baseline_check": {
                k: sel_report[k] for k in ("beats_cross_fit_constant", "beats_ln2", "beats_constant")
            },
            "before": prob_block(p, y),
            "after_out_of_fold": kind_blocks[cal.kind],
            "after_in_sample_fit": prob_block(cal.apply(p), y),
            "out_of_fold_by_kind": kind_blocks,
        }
        log(
            f"[D3 {name}] chosen {cal.kind}; cross-fit LL "
            + ", ".join(f"{k} {v:.4f}" for k, v in sel_report["cross_fit_log_loss"].items())
            + f"; constant {sel_report['constant_cross_fit_log_loss']:.4f} (ln2 {sel_report['ln2']:.4f}); "
            f"beats cross-fit constant: {sel_report['beats_cross_fit_constant']}, beats ln2: {sel_report['beats_ln2']}; bound hits: {cal.bound_hits() or 'none'}; "
            f"fit range {cal.fit_range}"
        )
    return cals, report


def orientation_check(b: Bundle, closes: dict[str, Close]) -> dict[str, Any]:
    """Vectorised cover/over probabilities against Prediction.p_spread / p_total on a sample (sign errors are silent)."""
    ca = contract_arrays(b, closes)
    worst = 0.0
    checked = 0
    for head in ("cover", "over"):
        pos = np.arange(0, len(ca[head]["idx"]), max(1, len(ca[head]["idx"]) // 25))[:25]
        ints = np.where(np.abs(ca[head]["line"] - np.round(ca[head]["line"])) < 1e-9)[0][:5]
        for k in [*pos.tolist(), *ints.tolist()]:
            i = int(ca[head]["idx"][k])
            g = b.games[i]
            pred = b.res.model.predict(g.query())
            line = float(ca[head]["line"][k])
            ref = (
                pred.p_spread("home", line)["p_nopush"]
                if head == "cover"
                else pred.p_total("over", line)["p_nopush"]
            )
            worst = max(worst, abs(ref - float(ca[head]["p"][k])))
            checked += 1
    if worst > 1e-9:
        raise RuntimeError(f"vectorised cover/over probabilities disagree with Prediction by {worst}")
    return {"checked": checked, "max_abs_diff": worst}


# ================================================================================================ references
def load_v5_replay() -> dict[str, dict[str, float]]:
    """v5 replay rows, seasons <= 2024 only; a row with a missing, non-int or sealed season is dropped at parse."""
    out: dict[str, dict[str, float]] = {}
    with REPLAY.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            s = r.get("season")
            if isinstance(s, bool) or not isinstance(s, int) or s >= min(SEALED_SEASONS):
                continue
            out[str(r["event_id"])] = {
                "season": s,
                "raw_margin": float(r["raw_margin"]),
                "raw_total": float(r["raw_total"]),
                "margin": float(r["margin"]),
                "total": float(r["total"]),
            }
    return out


def v52_walk_forward(
    replay: dict[str, dict[str, float]], frame_games: dict[str, Game]
) -> dict[str, dict[str, float]]:
    """Raw-to-calibrated linear maps fitted on seasons < 2024 (the loss-report method), applied to 2024 rows.

    Outcomes for the fit come from the frame (the replay's own `total` has at least one corrupt row).
    """
    fit_rows = [
        (r["raw_margin"], r["raw_total"], frame_games[e])
        for e, r in replay.items()
        if r["season"] < VAL and e in frame_games and frame_games[e].final
    ]
    xm = np.array([a for a, _, _ in fit_rows])
    ym = np.array([g.home_score - g.away_score for _, _, g in fit_rows], dtype=float)  # type: ignore[operator]
    xt = np.array([a for _, a, _ in fit_rows])
    yt = np.array([g.total for _, _, g in fit_rows], dtype=float)
    bm = np.polyfit(xm, ym, 1)
    bt = np.polyfit(xt, yt, 1)
    sigma = float(np.sqrt(np.mean((ym - np.polyval(bm, xm)) ** 2)))
    out = {}
    for e, r in replay.items():
        if r["season"] == VAL and e in frame_games:
            out[e] = {
                "proj_margin": float(np.polyval(bm, r["raw_margin"])),
                "proj_total": float(np.polyval(bt, r["raw_total"])),
                "sigma": sigma,
            }
    out["_fit"] = {  # type: ignore[assignment]
        "margin_slope": float(bm[0]),
        "margin_intercept": float(bm[1]),
        "total_slope": float(bt[0]),
        "total_intercept": float(bt[1]),
        "sigma": sigma,
        "n_fit": len(fit_rows),
    }
    return out


def references(frame: Any, closes: dict[str, Close], sel: Bundle, b0: Bundle) -> dict[str, Any]:
    from scipy.special import ndtr

    games24 = {g.event_id: g for g in universe_games(frame, [VAL])}
    tr = read_json(TRACER)
    ch = tr["chosen"]
    scored = [g for g in universe_games(frame, range(2017, VAL + 1))]
    elo = walk(frame, EloParams(ch["k"], ch["home_elo_points"], ch["regress_toward_class_mean"]), scored)
    scale = ch["scale_points_per_elo"]
    elo_rows = []
    for g in universe_games(frame, [VAL]):
        p = elo[g.event_id]
        elo_rows.append(
            {
                "event_id": g.event_id,
                "season": g.season,
                "game_class": g.game_class,
                "min_gp": p["min_gp"],
                "week": g.week,
                "postseason": g.postseason,
                "lined": bool(g.event_id in closes and closes[g.event_id].home_spread_line is not None),
                "margin": g.home_score - g.away_score,  # type: ignore[operator]
                "total": g.total,
                "proj_margin": scale * p["diff"],
                "proj_total": p["total_base"],
                "p_home": p["p_home"],
            }
        )
    elo_metrics = score_rows(elo_rows, subsets=SUBSETS_REPORT)
    replay = load_v5_replay()
    v52 = v52_walk_forward(replay, {g.event_id: g for g in frame.games})
    fit_info = v52.pop("_fit")
    v52_rows = []
    for e, r in v52.items():
        g = games24.get(e)
        if g is None:
            continue
        z = r["proj_margin"] / r["sigma"]
        v52_rows.append(
            {
                "event_id": e,
                "season": g.season,
                "game_class": g.game_class,
                "min_gp": 99,
                "week": g.week,
                "postseason": g.postseason,
                "lined": bool(e in closes and closes[e].home_spread_line is not None),
                "margin": g.home_score - g.away_score,  # type: ignore[operator]
                "total": g.total,
                "proj_margin": r["proj_margin"],
                "proj_total": r["proj_total"],
                "p_home": float(ndtr(z)),
            }
        )
    # identical row sets: replay rows x spread-lined (margin) and replay rows x total-lined (total)
    if [g.event_id for g in sel.games] != [g.event_id for g in b0.games]:
        raise RuntimeError("selected and B0 bundles cover different games")
    idx = {g.event_id: i for i, g in enumerate(sel.games) if g.season == VAL}
    v52_by = {r["event_id"]: r for r in v52_rows}
    elo_by = {r["event_id"]: r for r in elo_rows}

    def cmp(kind: str) -> dict[str, Any]:
        ids = [
            e
            for e in idx
            if e in v52_by
            and e in closes
            and (closes[e].home_spread_line if kind == "margin" else closes[e].total_line) is not None
        ]
        out: dict[str, Any] = {"n": len(ids)}
        for name, fn in {
            "selected": lambda e, i=idx: (sel.mu_m if kind == "margin" else sel.mu_t)[i[e]],
            "B0": lambda e, i=idx: (b0.mu_m if kind == "margin" else b0.mu_t)[i[e]],
            "elo": lambda e: elo_by[e]["proj_margin" if kind == "margin" else "proj_total"],
            "v5.2_walk_forward": lambda e: v52_by[e]["proj_margin" if kind == "margin" else "proj_total"],
            "espn_close": lambda e: (
                -closes[e].home_spread_line if kind == "margin" else closes[e].total_line  # type: ignore[operator]
            ),
        }.items():
            actual = np.array(
                [
                    (games24[e].home_score - games24[e].away_score) if kind == "margin" else games24[e].total  # type: ignore[operator]
                    for e in ids
                ],
                dtype=float,
            )
            proj = np.array([fn(e) for e in ids], dtype=float)
            out[name] = {"mae": float(np.abs(actual - proj).mean()), "bias": float((actual - proj).mean())}
        return out

    return {
        "elo": {
            "params": ch,
            "metrics_2024": elo_metrics,
            "tracer_json_all_check": tr["metrics_2024"]["all"],
        },
        "v5.2_walk_forward": {
            "method": "v5 replay raw margin/total -> linear map fitted on seasons 2016-2023 outcomes; "
            "P(home win) is a normal approximation with the RMS residual of that fit (labelled approximate)",
            "fit": fit_info,
            "n_2024_rows": len(v52_rows),
            "metrics_2024": score_rows(v52_rows, subsets=["all", "FBS-FBS", "FBS-FCS", "lined"]),
        },
        "identical_rows_margin": cmp("margin"),
        "identical_rows_total": cmp("total"),
        "espn_close_note": "ESPN consensus close, benchmark only (untimestamped; never a model input)",
    }


# ================================================================================================ questions
def home_by_season(b: Bundle) -> dict[str, Any]:
    out: dict[str, Any] = {}
    home_coef = b.res.fit.heads.beta_margin[b.res.fit.heads.margin_names.index("home")]
    for s in SCORE_SEASONS:
        idx = [
            i for i, g in enumerate(b.games) if g.season == s and g.game_class == "FBS-FBS" and not g.neutral
        ]
        if not idx:
            continue
        mm = b.margin[idx]
        mu = b.mu_m[idx]
        out[str(s)] = {
            "n": len(idx),
            "empirical_home_margin": float(mm.mean()),
            "mean_residual_actual_minus_projected": float((mm - mu).mean()),
            "mean_adaptive_home_term": float(np.mean([b.pts[i].adj_home for i in idx])),
            "fitted_constant_home_coefficient": float(home_coef),
            "in_fit": s <= 2023,
        }
    return out


def q4_gap(runner: Runner, configs: dict[str, tuple[RatingConfig, ModelConfig]]) -> dict[str, Any]:
    """One-season-ahead FBS-FCS gap forecast: fit seasons <= s-1, score season s, for s = 2021-2024."""
    out: dict[str, Any] = {}
    for name, (rc, mc) in configs.items():
        per: dict[str, Any] = {}
        for s in (2021, 2022, 2023, 2024):
            guard_seasons([s], None)
            fit = tuple(range(2017, s))
            predict = (2016, *range(2017, s + 1))
            res = fit_pipeline(runner.engines.get(rc), mc, fit_seasons=fit, predict_seasons=predict)
            rows = [
                (g, res.points[g.event_id])
                for g in universe_games(runner.frame, [s])
                if g.event_id in res.points
            ]
            block = {}
            for cls in ("FBS-FCS", "FBS-FBS"):
                err = np.array(
                    [
                        (g.home_score - g.away_score) - p.mu_margin  # type: ignore[operator]
                        for g, p in rows
                        if g.game_class == cls
                    ]
                )
                block[cls] = {
                    "n": len(err),
                    "bias": float(err.mean()) if len(err) else None,
                    "mae": float(np.abs(err).mean()) if len(err) else None,
                }
            per[str(s)] = block
        out[name] = per
        log(f"[Q4 {name}] " + ", ".join(f"{s}: {per[s]['FBS-FCS']['bias']:+.2f}" for s in per))
    return out


# ================================================================================================ ablation
def run_ablation() -> int:
    frame = load_frame()
    manifest = read_json(MANIFEST)
    closes, lines_sha = load_closes(VAL)
    runner = Runner(frame, closes, lines_sha, manifest["snapshot_sha256"])
    cur_r, cur_m = RatingConfig(), ModelConfig()
    arms: dict[str, dict[str, Any]] = {}
    steps_out: list[dict[str, Any]] = []

    b0r = runner.arm("B0", "B0", cur_r, cur_m)
    arms["B0"] = b0r
    m0 = b0r["metrics"]["all"]
    anchors = {
        "margin_mae": (m0["margin_mae"], 12.910),
        "total_mae": (m0["total_mae"], 12.733),
        "lined_model_mae": (b0r["vs_close"]["lined_margin"]["model_mae"], 12.857),
        "lined_close_mae": (b0r["vs_close"]["lined_margin"]["close_mae"], 11.912),
    }
    for name, (got, want) in anchors.items():
        if abs(got - want) > 0.0006:
            log(f"STOP: B0 anchor {name} {got:.4f} != T2a smoke {want}")
            return 3
    log("B0 anchors reproduce T2a smoke: " + ", ".join(f"{k} {v[0]:.3f}" for k, v in anchors.items()))
    inc_id = "B0"

    for sid, kind, cands in STEPS:
        inc_val = metric_of(arms[inc_id], kind)
        results = []
        for arm_id, mods in cands:
            rc = replace(cur_r, **mods.get("r", {}))
            mc = replace(cur_m, **mods.get("m", {}))
            res = runner.arm(arm_id, sid, rc, mc)
            arms[arm_id] = res
            results.append((arm_id, rc, mc, metric_of(res, kind)))
        best_id, best_rc, best_mc, best_val = min(results, key=lambda t: t[3])  # first wins ties
        thr = THRESHOLDS[kind]
        delta = inc_val - best_val
        keep = delta >= thr - 1e-12
        steps_out.append(
            {
                "step": sid,
                "metric": {"margin": "margin_mae", "total": "total_mae", "ml_ll": "moneyline_log_loss"}[kind],
                "threshold": thr,
                "incumbent_before": inc_id,
                "incumbent_value": inc_val,
                "candidates": [
                    {"arm": a, "value": v, "improvement_vs_incumbent": inc_val - v} for a, _, _, v in results
                ],
                "best_candidate": best_id,
                "kept": keep,
                "kept_arm": best_id if keep else None,
                "running_best_after": best_id if keep else inc_id,
            }
        )
        log(
            f"[{sid}] incumbent {inc_id} {inc_val:.4f}; best {best_id} {best_val:.4f}; "
            f"delta {delta:+.4f} (need {thr}) -> {'KEEP' if keep else 'drop'}"
        )
        if keep:
            cur_r, cur_m, inc_id = best_rc, best_mc, best_id

    selected_id = inc_id
    sel = runner.bundle(cur_r, cur_m)
    orient = orientation_check(sel, closes)
    log(f"orientation check: {orient}")

    # D3: calibrators per head on the selected configuration
    cals, d3 = d3_stage(sel, closes)
    final_fit = Fit(sel.res.fit.mcfg, sel.res.fit.rcfg, sel.res.fit.heads, sel.res.fit.dist, cals)
    n_kind_arms = len(KINDS) - 1
    sel_metrics = arms[selected_id]["metrics"]["all"]
    lined_sel = arms[selected_id]["vs_close"]["lined_margin"]
    leak = lined_sel["model_mae"] < lined_sel["close_mae"]
    log(
        f"selected {selected_id}: margin MAE {sel_metrics['margin_mae']:.3f}, lined {lined_sel['model_mae']:.3f} "
        f"vs close {lined_sel['close_mae']:.3f}; LEAK-SUSPECT={leak}"
    )

    b0 = runner.bundle(RatingConfig(), ModelConfig())
    refs = references(frame, closes, sel, b0)

    # variants (labelled, never primary; not arms)
    no2020 = tuple(s for s in FIT_SEASONS if s != 2020)
    v2 = runner.arm("V2_fit_without_2020", "V2", cur_r, cur_m, fit=no2020)
    variants = {
        "V2_fit_without_2020": {
            "label": "COVID sensitivity: 2020 excluded from stage-2 and distribution fits only (ratings still use 2020 games)",
            "arm": v2,
        },
        "V1_cfbd_priors": {
            "built": False,
            "label": "LEAK-RISK (current-revised priors, as_published_verified false); never primary",
            "reason": "SKIPPED by orchestrator decision (2026-11-28): CFBD priors are revised, not as-published, "
            "data (leak risk) and can never be primary; nf_ratings also has no prior-mean hook",
        },
    }

    # Q4 configurations: B0, the selection, and the selection with / without the FCS block
    q4_cfgs: dict[str, tuple[RatingConfig, ModelConfig]] = {"B0": (RatingConfig(), ModelConfig())}
    q4_cfgs["selected"] = (cur_r, cur_m)
    q4_cfgs["selected_fcs_block_off"] = (cur_r, replace(cur_m, fcs_block=False, fcs_k=1))
    q4_cfgs["selected_fcs_block_k1"] = (cur_r, replace(cur_m, fcs_block=True, fcs_k=1))
    q4_cfgs["selected_fcs_block_k2"] = (cur_r, replace(cur_m, fcs_block=True, fcs_k=2))
    seen: dict[str, str] = {}
    for name in list(q4_cfgs):
        key = canonical_sha256([q4_cfgs[name][0].key(), q4_cfgs[name][1].key()])
        if key in seen:
            del q4_cfgs[name]
        else:
            seen[key] = name
    q4 = q4_gap(runner, q4_cfgs)

    n_arm_runs = sum(len(c) for _, _, c in STEPS)
    multiplicity = {
        "structural_arm_evaluations": n_arm_runs,
        "calibrator_kind_evaluations": 3 * n_kind_arms,
        "total_arms_examined": n_arm_runs + 3 * n_kind_arms,
        "steps": len(STEPS) + 1,
        "not_counted": [
            "B0 (anchor)",
            "V2 sensitivity",
            "Q4 refits",
            "Elo / v5.2 / close references",
            (
                "T2a smoke runs on 2024 (nf_run.py smoke, no keep rule applied): B0, garbage, cap_hard28, "
                "cap_soft35, excl_fcsfcs, hl45 (margin MAE 14.078), hl90_k06_l8 (14.704), fcs_k2, t_level2, "
                "normal_cond, t_nocond, turnover_only; the two half-life smoke runs motivated the declared "
                "prior-by-mean-weight rule"
            ),
            "T2a smoke ALL_ON configuration on 2024 (margin MAE 12.769, total MAE 12.656): not an arm",
            (
                "T2a total-head alpha checks on 2024 (l2 / l1 at alpha 1e-3 and 1e-9, total MAE 12.676 / 12.676 / "
                "12.656 / 12.658)"
            ),
        ],
        "seen_before_the_declared_rules": (
            "Every item under not_counted that touched 2024 numbers was looked at before the arms ran; the 34 counted "
            "evaluations understate how many 2024 looks informed the design"
        ),
    }
    paired: dict[str, Any] = {}
    for s in steps_out:
        if s["metric"] == "moneyline_log_loss":
            continue
        pkey = "margin_abs_err" if s["metric"] == "margin_mae" else "total_abs_err"
        paired[s["step"]] = {
            "metric": s["metric"],
            "incumbent": s["incumbent_before"],
            "best_candidate": s["best_candidate"],
            "kept": s["kept"],
            **paired_gain(runner.pergame[s["incumbent_before"]], runner.pergame[s["best_candidate"]], pkey),
        }
    cumulative = {
        "margin_mae_B0_to_selected": paired_gain(
            runner.pergame["B0"], runner.pergame[selected_id], "margin_abs_err"
        ),
        "total_mae_B0_to_selected": paired_gain(
            runner.pergame["B0"], runner.pergame[selected_id], "total_abs_err"
        ),
    }
    paired_gains = {
        "method": paired_gain.__doc__,
        "seed": PAIRED_SEED,
        "bootstrap_resamples": PAIRED_BOOT,
        "steps": paired,
        "cumulative": cumulative,
        "decisions_unchanged": "the keep rule was pinned before the arms ran; these intervals do not change any decision",
    }
    selection_bias = {
        "label": "SELECTION-BIASED",
        "text": (
            "Every 2024 number of the selected configuration (and of every arm) is optimistic: the configuration was "
            f"chosen from {multiplicity['total_arms_examined']} counted evaluations on these same 919 games, the kept "
            "steps M9, T1 and T3 cleared the 0.02 keep threshold narrowly, and the calibrators were fitted and chosen "
            "on the same rows. The 2025 holdout is the only unbiased read."
        ),
        "applies_to": [
            f"arms.{selected_id}",
            "references.identical_rows_*.selected",
            "questions.*.selected",
            "d3.*.before/after_in_sample_fit",
        ],
    }
    selected = {
        "arm_id": selected_id,
        "rating_config": cur_r.key(),
        "model_config": cur_m.key(),
        "changes_from_B0": config_diff(cur_r, cur_m),
        "kept_steps": [s["step"] for s in steps_out if s["kept"]],
        "dropped_steps": [s["step"] for s in steps_out if not s["kept"]],
        "calibrators": {k: v.to_dict() for k, v in cals.items()},
        "probability_policy": {
            "primary": "RAW model probabilities (moneyline, cover, over): the unsuffixed p_* fields",
            "secondary": f"calibrated values carry the suffix {CAL_SUFFIX!r}: the cover and over maps were fitted at "
            "the ESPN consensus close only and extrapolate one-sided maps at any other line; only meaningful inside "
            "the raw-probability range recorded as each calibrator's fit_range (Calibrator.in_fitted_range)",
            "moneyline_calibrator": "none (unchanged)",
            "d3_strict": "calibrators come from select_calibrator_strict: a map that loses to either baseline is none",
        },
        "fit_sha_without_calibrators": sel.res.fit.sha(),
        "fit_with_calibrators": final_fit.to_dict(),
        "fit_with_calibrators_sha": final_fit.sha(),
        "fit_seasons": list(FIT_SEASONS),
        "orientation_check": orient,
    }
    questions = {
        "Q1_fcs_and_early_bias_with_and_without_fcs_block": {
            name: {
                "FBS-FCS": arms[a]["metrics"]["FBS-FCS"],
                "early": arms[a]["metrics"]["early"],
                "late_FBS-FBS": arms[a]["metrics"]["late_FBS-FBS"],
            }
            for name, a in {
                "B0": "B0",
                "incumbent_before_M8": steps_out[[s["step"] for s in steps_out].index("M8")][
                    "incumbent_before"
                ],
                "M8_fcs_block_k1": "M8_fcs_block_k1",
                "M8_fcs_block_k2": "M8_fcs_block_k2",
                "selected": selected_id,
            }.items()
        },
        "Q3_total_lean": {
            name: {"vs_close_total": arms[a]["vs_close"]["lined_total"], "tiers": arms[a]["total_tiers"]}
            for name, a in {
                "B0": "B0",
                "L2_total_head_running_best_before_T3": steps_out[[s["step"] for s in steps_out].index("T3")][
                    "incumbent_before"
                ],
                "L1_median_total_head_T3": "T3_median_l1",
            }.items()
        },
        "Q2_calibration_before_after": d3,
        "Q4_one_season_ahead_fbs_fcs": q4,
        "Q5_home_edge_by_season_selected": home_by_season(sel),
        "Q5_home_edge_by_season_M10": None,
        "Q7_fcs_fcs_excluded_vs_incumbent": {
            "M11": {
                "FBS-FCS": arms["M11_exclude_fcs_fcs"]["metrics"]["FBS-FCS"],
                "early": arms["M11_exclude_fcs_fcs"]["metrics"]["early"],
                "all": arms["M11_exclude_fcs_fcs"]["metrics"]["all"],
            },
            "incumbent_before_M11": {
                "arm": steps_out[[s["step"] for s in steps_out].index("M11")]["incumbent_before"],
                "FBS-FCS": arms[steps_out[[s["step"] for s in steps_out].index("M11")]["incumbent_before"]][
                    "metrics"
                ]["FBS-FCS"],
                "early": arms[steps_out[[s["step"] for s in steps_out].index("M11")]["incumbent_before"]][
                    "metrics"
                ]["early"],
            },
        },
        "not_answerable_on_2024": ["Q6 (2026 gains vs 2016-2025)", "Q8 (v7.1 subset gains)"],
    }
    m10 = runner.bundle(*(replace(cur_r), replace(cur_m, home_adaptive=True)))
    questions["Q5_home_edge_by_season_M10"] = home_by_season(m10)

    result = {
        "declared": DECLARED,
        "inputs": {
            "snapshot_sha256": manifest["snapshot_sha256"],
            "espn_lines_sha256": lines_sha,
            "code_sha_modules": list(CHECKPOINT_MODULES),
            "code_sha": runner.code,
            "subset_definitions": SUBSET_DEFINITIONS,
        },
        "b0_anchor": {k: {"got": v[0], "expected_t2a_smoke": v[1]} for k, v in anchors.items()},
        "arms": arms,
        "steps": steps_out,
        "selected": selected,
        "tripwire": {
            "lined_margin_mae_model": lined_sel["model_mae"],
            "lined_margin_mae_close": lined_sel["close_mae"],
            "leak_suspect": bool(leak),
        },
        "multiplicity": multiplicity,
        "paired_gains": paired_gains,
        "selection_bias": selection_bias,
        "references": refs,
        "variants": variants,
        "prior_verdicts": PRIOR_VERDICTS,
        "questions": questions,
        "d3": d3,
    }
    write_json(OUT / "ablations.json", result)
    from nf_ablate_md import render

    (OUT / "ablations.md").write_text(render(result), encoding="utf-8", newline="\n")
    log("wrote ablations.json and ablations.md")
    return 2 if leak else 0


def determinism(arm_ids: list[str]) -> int:
    """Recompute arms in this fresh process, bypassing checkpoints and preload, and compare with ==."""
    frame = load_frame()
    manifest = read_json(MANIFEST)
    closes, lines_sha = load_closes(VAL)
    runner = Runner(frame, closes, lines_sha, manifest["snapshot_sha256"])
    saved = read_json(OUT / "ablations.json")
    table: dict[str, Any] = {}
    ok = True
    for arm_id in arm_ids:
        old = saved["arms"].get(arm_id) or saved["variants"].get(arm_id, {}).get("arm")
        if old is None:
            log(f"unknown arm {arm_id}")
            return 4
        rc = RatingConfig(
            **{
                **old["rating_config"],
                "cap": tuple(old["rating_config"]["cap"]) if old["rating_config"].get("cap") else None,
            }
        )
        mc = ModelConfig(**old["model_config"])
        new = runner.arm(arm_id, old["group"], rc, mc, tuple(old["fit_seasons"]), use_checkpoint=False)
        fresh = json.loads(json.dumps(clean(new), sort_keys=True))
        same = fresh == old
        table[arm_id] = {
            "identical_to_stored": same,
            "fresh_sha": canonical_sha256(fresh),
            "stored_sha": canonical_sha256(old),
            "margin_mae": new["metrics"]["all"]["margin_mae"],
            "total_mae": new["metrics"]["all"]["total_mae"],
        }
        ok = ok and same
        log(f"[determinism {arm_id}] identical={same}")
    write_json(OUT / "ablations_determinism.json", {"arms": table, "all_identical": ok})
    return 0 if ok else 5


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ablate", "render", "determinism"])
    ap.add_argument("--arms", default="B0,M2_kappa0.8_lambda8,T3_median_l1,D1_student_t_cond_scale")
    args = ap.parse_args(argv)
    if args.command == "ablate":
        return run_ablation()
    if args.command == "render":
        from nf_ablate_md import render

        data = read_json(OUT / "ablations.json")
        (OUT / "ablations.md").write_text(render(data), encoding="utf-8", newline="\n")
        return 0
    return determinism([a for a in args.arms.split(",") if a])


if __name__ == "__main__":
    sys.exit(main())
