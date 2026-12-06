"""NCAAF investigation (A), 2026-11-27: is v7.1's 2026 gap to the ESPN close an early-season problem?

Research only. Nothing served, promoted, configured, calibrated, ledgered or buyer-related is touched; the runtime
ledger is opened read-only (PnL keys). Reuses the phase-1 / forward / challenger modules by import (unedited).

Commands (blocking order):
  discover     prior seasons only (season <= 2025): weekly / games-played / FBS-FCS / conference gap tables, the
               pinned expected-gap model (form chosen on the validation window), N, LOSO season residuals
  rule         write the addendum (inv-weekly-1) JSON + sha256 stamp, citing addendum-3 / addendum-4 shas
  verify-pin   check the addendum sha and the pinned file hashes
  coverage     OUTCOME-FREE 2026 coverage, MDE and the outcome-free mechanism check (v7.1 vs close disagreement)
  dryrun       the full read pipeline on synthetic 2026 outcomes, written outside outputs/
  run          THE ONE logged read of the settled 2026 outcomes (W2 cohort + fresh W3); needs --opt-in

Definitions: gap_i = |y_i - v7.1_i| - |y_i - close_i| (home-margin points, lined games); excess_i = gap_i -
expected_i (the pinned expected-gap model). gpmin = min(home_games, away_games) from the v7.1 walk rows (games of
history the model has for each team at the decision time).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in ("challenger_261127", "forward_261127", "feature_lab_261127", "baseline_261127", ""):
    sys.path.insert(0, str(HERE.parent / _p))

import challenger as ch

acc = ch.acc
pnl = ch.pnl
fw = ch.fw
fc = ch.fc
nc = ch.nc
REPO = fw.REPO
OUT = REPO / "outputs" / "ncaaf" / "inv_weekly_261127"
DISCOVERY = OUT / "discovery.json"
DISCOVERY_MD = OUT / "discovery.md"
COVERAGE = OUT / "coverage.json"
READ_LOG = OUT / "read_log.jsonl"
RESULT = OUT / "result.json"
RULE_PATH = HERE / "rule_inv_weekly_261127.json"
RULE_SHA_PATH = HERE / "rule_inv_weekly_261127.sha256"

REF_SEASONS = tuple(range(2017, 2026))  # 2016 excluded: the v7.1 walk's cold-start season (no prior season)
OOS_SEASONS = (2023, 2024, 2025)  # fully out-of-sample for v7.1 stage 2 (fit <= 2022-11-11)
MAX_WEEK_2026 = 12  # the W2 cohort's last ESPN week
W3_WEEK = 13
FORMS: dict[str, str] = {
    "E0": "constant",
    "E1": "constant + 1{week <= 4}",
    "E2": "constant + 1 / (1 + gpmin)",
    "E3": "constant + max(0, 4 - gpmin)",
    "E4": "constant + 1 / (1 + gpmin) + fcs",
    "E5": "constant + max(0, 4 - gpmin) + fcs + nonconf",
    "E6": "per-week means (weeks 1..14 dummies, postseason dummy)",
    "E7": "constant + 1 / (1 + gpmin) + fcs + nonconf",
}
N_CANDIDATES = tuple(range(1, 9))
N_PLATEAU_GP = 8
N_TOLERANCE = 0.10
GP_BUCKETS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 9), (10, 99))
SEED = 17


# ================================================================================================ helpers
def mean(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else math.nan


def ci(values: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return {"n": int(ok.sum()), "estimate": mean(v)}
    s = fc.summarise(v[ok], np.asarray(labels)[ok], two_sided=True, alpha=0.05)
    return {"n": s["n"], "estimate": s["estimate"], "ci95": s["ci95"], "n_clusters": s["n_clusters"]}


def t_quantile(q: float, df: int) -> float:
    from scipy.stats import t

    return float(t.ppf(q, df))


def gap_week_slope(gap: np.ndarray, week: np.ndarray) -> float:
    """OLS slope of per-game gap on ESPN week (points per week)."""
    ok = np.isfinite(gap)
    g, w = gap[ok], np.asarray(week, float)[ok]
    if len(g) < 3 or np.ptp(w) == 0:
        return math.nan
    return float(np.polyfit(w, g, 1)[0])


def gp_bucket(g: float) -> str:
    for lo, hi in GP_BUCKETS:
        if lo <= g <= hi:
            return f"{lo}" if lo == hi else (f"{lo}+" if hi == 99 else f"{lo}-{hi}")
    return "na"


def design(form: str, week: np.ndarray, post: np.ndarray, gp: np.ndarray, fcs: np.ndarray, conf: np.ndarray):
    one = np.ones(len(week))
    if form == "E0":
        return np.column_stack([one])
    if form == "E1":
        return np.column_stack([one, (week <= 4) & ~post])
    if form == "E2":
        return np.column_stack([one, 1.0 / (1.0 + gp)])
    if form == "E3":
        return np.column_stack([one, np.maximum(0.0, 4.0 - gp)])
    if form == "E4":
        return np.column_stack([one, 1.0 / (1.0 + gp), fcs])
    if form == "E5":
        return np.column_stack([one, np.maximum(0.0, 4.0 - gp), fcs, ~conf])
    if form == "E6":
        cols = [((week == w) & ~post).astype(float) for w in range(1, 15)] + [post.astype(float)]
        return np.column_stack(cols)
    if form == "E7":
        return np.column_stack([one, 1.0 / (1.0 + gp), fcs, ~conf])
    raise ValueError(form)


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    # an all-zero dummy column (no training rows) gets the pooled mean, never 0
    empty = ~(x != 0).any(axis=0)
    if empty.any():
        beta[empty] = float(np.mean(y))
    return beta


def fit_form(form: str, f: Mapping[str, np.ndarray], m: np.ndarray, target: np.ndarray) -> np.ndarray:
    x = design(
        form, f["week"][m], f["post"][m], f["gp"][m], f["fcs"][m].astype(float), f["conf"][m].astype(bool)
    )
    return ols(x, target[m])


def predict(form: str, beta: Any, f: Mapping[str, np.ndarray]) -> np.ndarray:
    x = design(form, f["week"], f["post"], f["gp"], f["fcs"].astype(float), f["conf"].astype(bool))
    return x.astype(float) @ np.asarray(beta, float)


# ================================================================================================ prior frame
def prior_frame() -> dict[str, np.ndarray]:
    """Prior seasons (<= 2025) only: phase-1 baseline export + v7.1 walk games-of-history + v5 replay conference
    flag; outcomes through the guarded join_outcomes."""
    import pandas as pd

    ev = pnl._ev()
    b = fw._b()
    fr = ev.load_frame()
    oc, audit = nc.join_outcomes(fr.event_id.tolist())
    walk: dict[str, tuple] = {}
    for name in ("v71_walk", "v71_walk_holdout"):
        for r in b.load_copy(name):
            if r.get("home_games") is not None and r.get("away_games") is not None:
                walk[str(r["event_id"])] = (r["home_games"], r["away_games"])
    rep = {str(r["event_id"]): r for r in b.load_copy("v5_replay_rows")}
    pq = pd.read_parquet(b.PARQUET).set_index("event_id").reindex(fr.event_id)
    ids = fr.event_id
    missing = [e for e in ids if e not in walk or e not in rep]
    if missing:
        raise nc.PriorSeasonGuardError(f"{len(missing)} prior games without walk / replay rows")
    spec = ch.candidate_spec()
    p0 = fr.base["v71_p_home_cover"].to_numpy(float)
    return {
        "eid": ids,
        "season": fr.season,
        "week": fr.week.astype(int),
        "post": fr.post.astype(bool),
        "window": fr.window,
        "date": fr.date,
        "fcs": fr.is_fcs.astype(bool),
        "conf": np.array([bool(rep[e]["is_conf"]) for e in ids]),
        "gp": np.array([min(walk[e]) for e in ids], dtype=float),
        "y": np.array([oc[e]["margin"] for e in ids], dtype=float),
        "v71": fr.base["v71_mu"].to_numpy(float),
        "v5": fr.base["v5_mu"].to_numpy(float),
        "close": fr.base["close_home_margin"].to_numpy(float),
        "pc_v71": p0,
        "pc_cand": np.where(
            np.isfinite(p0), fc.apply_beta(spec["cover"]["coefs"], np.nan_to_num(p0, nan=0.5)), np.nan
        ),
        "pc_v5": pq["v5_p_home_cover_cond"].to_numpy(float),
        "_audit": audit,
    }


def losses_of(f: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    y, c = f["y"], f["close"]
    lined = np.isfinite(c)
    out = {
        "lined": lined,
        "abs_v71": np.abs(y - f["v71"]),
        "abs_v5": np.abs(y - f["v5"]),
        "abs_close": np.where(lined, np.abs(y - c), np.nan),
        "err_v71": y - f["v71"],
        "err_v5": y - f["v5"],
        "err_close": np.where(lined, y - c, np.nan),
    }
    out["gap_v71"] = np.where(lined, out["abs_v71"] - out["abs_close"], np.nan)
    out["gap_v5"] = np.where(lined, out["abs_v5"] - out["abs_close"], np.nan)
    res = y - c  # home margin minus the close home margin: home covers when > 0
    yc = np.where(lined & (res != 0), (res > 0).astype(float), np.nan)
    for k in ("v71", "cand", "v5"):
        p = f.get(f"pc_{k}")
        if p is not None:
            out[f"cb_{k}"] = np.where(np.isfinite(yc) & np.isfinite(p), (p - yc) ** 2, np.nan)
    return out


def block(f: Mapping[str, np.ndarray], L: Mapping[str, np.ndarray], m: np.ndarray, labels: np.ndarray):
    """Accuracy summary of rows ``m`` (lined rows for every gap / close metric)."""
    ml = m & L["lined"]
    out = {
        "n_games": int(m.sum()),
        "n_lined": int(ml.sum()),
        "v71_mae": mean(L["abs_v71"][ml]),
        "v71_rmse": float(np.sqrt(mean(L["err_v71"][ml] ** 2))) if ml.any() else math.nan,
        "v71_bias": mean(L["err_v71"][ml]),
        "v5_mae": mean(L["abs_v5"][ml]),
        "v5_rmse": float(np.sqrt(mean(L["err_v5"][ml] ** 2))) if ml.any() else math.nan,
        "v5_bias": mean(L["err_v5"][ml]),
        "close_mae": mean(L["abs_close"][ml]),
        "close_rmse": float(np.sqrt(mean(L["err_close"][ml] ** 2))) if ml.any() else math.nan,
        "close_bias": mean(L["err_close"][ml]),
        "gap_v71": ci(L["gap_v71"][ml], labels[ml]),
        "gap_v5": ci(L["gap_v5"][ml], labels[ml]),
    }
    for k in ("v71", "cand", "v5"):
        if f"cb_{k}" in L:
            out[f"cover_brier_{k}"] = mean(L[f"cb_{k}"][ml])
    return out


# ================================================================================================ discovery
def choose_n(gap: np.ndarray, gp: np.ndarray, m: np.ndarray) -> dict[str, Any]:
    """Validation-window rule: N = the smallest g in N_CANDIDATES whose mean gap over games with gpmin >= g is
    within N_TOLERANCE points of the plateau (mean gap over gpmin >= N_PLATEAU_GP)."""
    plateau = mean(gap[m & (gp >= N_PLATEAU_GP)])
    tail = {g: mean(gap[m & (gp >= g)]) for g in N_CANDIDATES}
    n_pick = next((g for g in N_CANDIDATES if tail[g] <= plateau + N_TOLERANCE), N_PLATEAU_GP)
    return {"N": int(n_pick), "plateau": plateau, "tail_mean_by_g": {str(g): v for g, v in tail.items()}}


def subsets(f: Mapping[str, np.ndarray], n_hist: int, lined: np.ndarray) -> dict[str, np.ndarray]:
    """Pinned 2026-comparable subsets (regular season, ESPN weeks 1..12, lined)."""
    reg = ~f["post"] & (f["week"] <= MAX_WEEK_2026) & lined
    out = {
        "all_w1_12": reg,
        "fbs_fbs_w1_12": reg & ~f["fcs"],
        "early_gp_lt_N": reg & (f["gp"] < n_hist),
        "late_gp_ge_N": reg & (f["gp"] >= n_hist),
        "late_gp_ge_N_fbs_fbs": reg & (f["gp"] >= n_hist) & ~f["fcs"],
    }
    for w in range(1, MAX_WEEK_2026 + 1):
        out[f"tail_w{w}_12"] = reg & (f["week"] >= w)
        out[f"week_{w}"] = reg & (f["week"] == w)
    out[f"week_{W3_WEEK}"] = ~f["post"] & (f["week"] == W3_WEEK) & lined
    return out


def loso_residuals(
    f: Mapping[str, np.ndarray], gap: np.ndarray, form: str, n_hist: int, seasons: Sequence[int]
) -> dict[str, Any]:
    """Per reference season s: the form fit on the OTHER reference seasons, residual = mean(gap - expected) over
    each pinned subset of season s. The SD over seasons is the between-season yardstick for 2026."""
    lined = np.isfinite(gap)
    subs = subsets(f, n_hist, lined)
    ref = np.isin(f["season"], seasons) & lined
    res: dict[str, dict[str, float]] = defaultdict(dict)
    raw: dict[str, dict[str, float]] = defaultdict(dict)
    for s in seasons:
        tr = ref & (f["season"] != s)
        beta = fit_form(form, f, tr, gap)
        pred = predict(form, beta, f)
        for name, m in subs.items():
            mm = m & (f["season"] == s)
            if mm.sum() >= 5:
                res[name][str(s)] = float(np.mean(gap[mm] - pred[mm]))
                raw[name][str(s)] = float(np.mean(gap[mm]))
    out = {}
    for name in subs:
        v = np.array(list(res[name].values()))
        k = len(v)
        sd = float(np.std(v, ddof=1)) if k >= 3 else math.nan
        t = t_quantile(0.975, k - 1) if k >= 2 else math.nan
        out[name] = {
            "n_seasons": k,
            "residual_by_season": res[name],
            "raw_gap_by_season": raw[name],
            "mean_residual": float(v.mean()) if k else math.nan,
            "sd_residual": sd,
            "pi_half_width": t * sd * math.sqrt(1 + 1 / k) if k >= 3 else math.nan,
        }
    return out


def cmd_discover(_: argparse.Namespace) -> int:
    t0 = time.time()
    f = prior_frame()
    audit = f.pop("_audit")
    L = losses_of(f)
    gap = L["gap_v71"]
    lined = L["lined"]
    ref = np.isin(f["season"], REF_SEASONS)
    sw = np.array([f"{s}-{w:02d}" for s, w in zip(f["season"], f["week"], strict=True)])
    dates = np.array([f"{d}" for d in f["date"]])
    ideas: list[dict[str, Any]] = []

    # --- reproduction gate: the phase-1 baseline-card numbers
    repro = {
        w: ci(gap[(f["window"] == w) & lined], sw[(f["window"] == w) & lined])
        for w in ("train", "validation", "holdout")
    }
    expect = {"train": (0.7342, 5065), "validation": (0.4411, 1715)}
    for w, (g, n) in expect.items():
        if abs(repro[w]["estimate"] - g) > 5e-4 or repro[w]["n"] != n:
            raise SystemExit(f"reproduction gate failed on {w}: {repro[w]} vs {g} / {n}")

    # --- tables
    by_season = {}
    for s in sorted(set(f["season"].tolist())):
        m = f["season"] == s
        by_season[str(s)] = {
            "full_season": block(f, L, m, dates),
            "regular_w1_12": block(f, L, m & ~f["post"] & (f["week"] <= MAX_WEEK_2026), dates),
            "weeks_1_4": block(f, L, m & ~f["post"] & (f["week"] <= 4), dates),
            "weeks_5_12": block(
                f, L, m & ~f["post"] & (f["week"] >= 5) & (f["week"] <= MAX_WEEK_2026), dates
            ),
        }
    by_week = {}
    for w in range(1, 15):
        m = ref & ~f["post"] & (f["week"] == w)
        blk = block(f, L, m, dates)
        blk["gap_by_season"] = {
            str(s): mean(gap[m & lined & (f["season"] == s)])
            for s in REF_SEASONS
            if (m & (f["season"] == s)).any()
        }
        blk["gap_v71_oos_2023_2025"] = mean(gap[m & lined & np.isin(f["season"], OOS_SEASONS)])
        by_week[str(w)] = blk
    by_week["post"] = block(f, L, ref & f["post"], dates)
    by_gp = {}
    for lo, hi in GP_BUCKETS:
        m = ref & ~f["post"] & (f["gp"] >= lo) & (f["gp"] <= hi)
        by_gp[gp_bucket(lo)] = block(f, L, m, dates)
    early = ~f["post"] & (f["week"] <= 4)
    by_class = {}
    for lab, m in (
        ("FBS-FBS", ~f["fcs"]),
        ("FBS-FCS", f["fcs"]),
        ("conference", f["conf"]),
        ("non-conference", ~f["conf"]),
        ("FBS-FBS non-conference", ~f["fcs"] & ~f["conf"]),
    ):
        by_class[lab] = {
            "all_regular": block(f, L, ref & ~f["post"] & m, dates),
            "weeks_1_4": block(f, L, ref & early & m, dates),
            "weeks_5_12": block(f, L, ref & ~f["post"] & (f["week"] >= 5) & (f["week"] <= 12) & m, dates),
        }

    # --- expected-gap model: fit each pinned form on the train window (reference seasons), score on validation
    tr = ref & lined & (f["window"] == "train")
    va = ref & lined & (f["window"] == "validation")
    ho = ref & lined & (f["window"] == "holdout")
    forms = {}
    for form, desc in FORMS.items():
        beta = fit_form(form, f, tr, gap)
        pred = predict(form, beta, f)
        forms[form] = {
            "description": desc,
            "train_beta": beta.tolist(),
            "mse_train": float(np.mean((gap[tr] - pred[tr]) ** 2)),
            "mse_validation": float(np.mean((gap[va] - pred[va]) ** 2)),
            "mse_holdout": float(np.mean((gap[ho] - pred[ho]) ** 2)),
            "mean_residual_validation": float(np.mean(gap[va] - pred[va])),
            "mean_residual_holdout": float(np.mean(gap[ho] - pred[ho])),
        }
        ideas.append(
            {
                "idea": f"expected-gap form {form}: {desc}",
                "where": "train fit, validation MSE",
                "result": f"validation MSE {forms[form]['mse_validation']:.4f}",
            }
        )
    best = min(forms, key=lambda k: (round(forms[k]["mse_validation"], 4), len(forms[k]["train_beta"])))
    trva = ref & lined
    beta_all = fit_form(best, f, trva, gap)
    nsel = choose_n(gap, f["gp"], va & ~f["post"])
    ideas.append(
        {
            "idea": "N rule (validation window)",
            "where": "validation",
            "result": f"N = {nsel['N']} (plateau {nsel['plateau']:.3f})",
        }
    )
    # v5 engine (served) expected-gap: same chosen form, reference seasons (descriptive comparator)
    g5 = L["gap_v5"]
    beta_v5 = fit_form(best, f, trva, g5)
    lo_ref = loso_residuals(f, gap, best, nsel["N"], REF_SEASONS)
    lo_ref_v5 = loso_residuals(f, g5, best, nsel["N"], REF_SEASONS)
    ideas.append(
        {
            "idea": "exclude 2016 (walk cold start) from the reference",
            "where": "all prior",
            "result": f"2016 full-season gap {by_season['2016']['full_season']['gap_v71']['estimate']:.3f} vs "
            f"2017-2025 seasons 0.39-0.78",
        }
    )
    oos_check = {
        name: {s: v for s, v in d["residual_by_season"].items() if int(s) in OOS_SEASONS}
        for name, d in lo_ref.items()
        if name in ("all_w1_12", "early_gp_lt_N", "late_gp_ge_N")
    }
    # train-window-only sensitivity: the chosen form's train fit, mean residual by season on all_w1_12
    pred_tr = predict(best, forms[best]["train_beta"], f)
    subs = subsets(f, nsel["N"], lined)
    sens_train = {
        str(s): float(
            np.mean(
                gap[subs["all_w1_12"] & (f["season"] == s)] - pred_tr[subs["all_w1_12"] & (f["season"] == s)]
            )
        )
        for s in REF_SEASONS
    }
    slopes = {}
    for s in sorted(set(f["season"].tolist())):
        m = subs["all_w1_12"] & (f["season"] == s)
        slopes[str(s)] = gap_week_slope(gap[m], f["week"][m])
    ref_sl = np.array([slopes[str(s)] for s in REF_SEASONS])
    ideas.append(
        {
            "idea": "trend of gap with week (per-season OLS slope, weeks 1-12)",
            "where": "all prior",
            "result": f"reference mean slope {ref_sl.mean():+.3f} points per week, SD {ref_sl.std(ddof=1):.3f}",
        }
    )
    payload = {
        "id": "ncaaf-inv-weekly-discovery-261127",
        "gap_week_slope_by_season": slopes,
        "gap_week_slope_ref": {
            "mean": float(ref_sl.mean()),
            "sd": float(ref_sl.std(ddof=1)),
            "n": len(ref_sl),
        },
        "as_of_utc": fw.now_iso(),
        "scope": "prior seasons only (season <= 2025, kickoff < 2026-08-01); 2016 kept in tables, excluded from the "
        "reference (walk cold start); v7.1 stage 2 fit <= 2022-11-11, so 2017-2022 are in-sample for stage 2 "
        "(ratings walk forward) and 2023-2025 fully out-of-sample",
        "definitions": {
            "gap": "|y - v7.1 margin| - |y - ESPN close home margin| (lined games), points",
            "gpmin": "min(home_games, away_games) of the v7.1 walk row (games of history at decision time)",
            "week": "ESPN season week (v5 replay / walk label); postseason separate",
        },
        "reproduction_gate": repro,
        "by_season": by_season,
        "by_week_ref": by_week,
        "by_gpmin_ref": by_gp,
        "by_class_ref": by_class,
        "forms": forms,
        "chosen_form": best,
        "chosen_beta_ref_2017_2025": beta_all.tolist(),
        "chosen_beta_v5_ref_2017_2025": beta_v5.tolist(),
        "n_history": nsel,
        "loso_v71": lo_ref,
        "loso_v5": lo_ref_v5,
        "oos_residuals_2023_2025": oos_check,
        "sensitivity_train_fit_residual_all_w1_12": sens_train,
        "ideas_log": ideas,
        "K_ideas": len(ideas),
        "prior_season_audit": nc.prior_season_audit({}, audit),
        "seconds": round(time.time() - t0, 1),
    }
    nc.write_result_json(DISCOVERY, payload)
    DISCOVERY_MD.write_text(render_discovery(payload), encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "chosen_form": best,
                "beta": beta_all.tolist(),
                "N": nsel,
                "K": len(ideas),
                "forms": {k: round(v["mse_validation"], 4) for k, v in forms.items()},
            },
            indent=1,
        )
    )
    return 0


# ================================================================================================ rendering helpers
def _f(x: Any, nd: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _g(d: Mapping[str, Any], nd: int = 2) -> str:
    if not d or d.get("estimate") is None:
        return "n/a"
    c = d.get("ci95")
    return f"{d['estimate']:.{nd}f}" + (f" [{c[0]:.{nd}f}, {c[1]:.{nd}f}]" if c else "")


def render_discovery(p: Mapping[str, Any]) -> str:
    out = [
        "# NCAAF weekly gap discovery (prior seasons only)",
        "",
        (
            f"Chosen expected-gap form **{p['chosen_form']}** ({FORMS[p['chosen_form']]}); reference fit 2017-2025 "
            f"beta {[round(b, 3) for b in p['chosen_beta_ref_2017_2025']]}. N = **{p['n_history']['N']}** games of "
            f"history (validation rule). K ideas = {p['K_ideas']}."
        ),
        "",
        "## Gap by season (v7.1 MAE minus close MAE, lined games)",
        "",
        "| Season | n | v7.1 MAE | close MAE | gap full season | gap weeks 1-12 | gap weeks 1-4 | gap weeks 5-12 | v5 gap full |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s, d in p["by_season"].items():
        fs = d["full_season"]
        out.append(
            f"| {s} | {fs['n_lined']} | {_f(fs['v71_mae'])} | {_f(fs['close_mae'])} | {_g(fs['gap_v71'])} | "
            f"{_g(d['regular_w1_12']['gap_v71'])} | {_g(d['weeks_1_4']['gap_v71'])} | "
            f"{_g(d['weeks_5_12']['gap_v71'])} | {_g(fs['gap_v5'])} |"
        )
    out += [
        "",
        "## Gap by week, reference seasons 2017-2025 pooled (date-clustered 95% CI)",
        "",
        "| Week | n | v7.1 MAE | close MAE | v7.1 bias | gap v7.1 | gap v5 engine | season min / max | OOS 2023-25 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for w, d in p["by_week_ref"].items():
        gs = list((d.get("gap_by_season") or {}).values())
        mm = f"{min(gs):.2f} / {max(gs):.2f}" if gs else "n/a"
        out.append(
            f"| {w} | {d['n_lined']} | {_f(d['v71_mae'])} | {_f(d['close_mae'])} | {_f(d['v71_bias'])} | "
            f"{_g(d['gap_v71'])} | {_g(d['gap_v5'])} | {mm} | {_f(d.get('gap_v71_oos_2023_2025'))} |"
        )
    out += [
        "",
        "## Gap by games of history (gpmin), reference seasons, regular season",
        "",
        "| gpmin | n | v7.1 MAE | close MAE | gap v7.1 | gap v5 |",
        "|---|---|---|---|---|---|",
    ]
    for g, d in p["by_gpmin_ref"].items():
        out.append(
            f"| {g} | {d['n_lined']} | {_f(d['v71_mae'])} | {_f(d['close_mae'])} | {_g(d['gap_v71'])} | "
            f"{_g(d['gap_v5'])} |"
        )
    out += [
        "",
        "## Gap by game class, reference seasons",
        "",
        "| Class | gap all regular (n) | gap weeks 1-4 (n) | gap weeks 5-12 (n) |",
        "|---|---|---|---|",
    ]
    for c, d in p["by_class_ref"].items():
        out.append(
            f"| {c} | {_g(d['all_regular']['gap_v71'])} ({d['all_regular']['n_lined']}) | "
            f"{_g(d['weeks_1_4']['gap_v71'])} ({d['weeks_1_4']['n_lined']}) | "
            f"{_g(d['weeks_5_12']['gap_v71'])} ({d['weeks_5_12']['n_lined']}) |"
        )
    out += [
        "",
        "## Expected-gap forms (train fit, reference seasons)",
        "",
        "| Form | Description | MSE train | MSE validation | MSE holdout | mean residual validation | holdout |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, d in p["forms"].items():
        out.append(
            f"| {k} | {d['description']} | {d['mse_train']:.4f} | {d['mse_validation']:.4f} | "
            f"{d['mse_holdout']:.4f} | {d['mean_residual_validation']:+.3f} | {d['mean_residual_holdout']:+.3f} |"
        )
    out += [
        "",
        "## Between-season yardstick (LOSO residual of the chosen form, 2017-2025)",
        "",
        "| Subset | seasons | mean residual | SD | 95% PI half-width |",
        "|---|---|---|---|---|",
    ]
    for k, d in p["loso_v71"].items():
        out.append(
            f"| {k} | {d['n_seasons']} | {_f(d['mean_residual'], 3)} | {_f(d['sd_residual'], 3)} | "
            f"{_f(d['pi_half_width'], 3)} |"
        )
    out += ["", "## Ideas log", ""] + [f"- {i['idea']} ({i['where']}): {i['result']}" for i in p["ideas_log"]]
    text = "\n".join(out) + "\n"
    nc.assert_no_american_odds(text)
    return text


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover").set_defaults(fn=cmd_discover)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
