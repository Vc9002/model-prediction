"""NCAAF investigation (A): the pinned addendum, the outcome-free coverage and THE ONE logged read on 2026.

python scripts/ncaaf_research/inv_weekly_261127/read.py rule | verify-pin | coverage | dryrun --out <dir> |
       run --opt-in <token>

The read covers the W2 cohort (764 settled 2026 games to kickoff 2026-11-21T01:00Z, ESPN close) and the fresh W3
games (2026-11-21..11-26, production v7.1 serving path, last ESPN pre-kickoff capture as the line). Everything it
compares against (expected-gap model, N, between-season residual SDs) is pinned from prior seasons in
outputs/ncaaf/inv_weekly_261127/discovery.json before any 2026 outcome is joined.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import weekly as wk

ch, acc, pnl, fw, fc, nc = wk.ch, wk.acc, wk.pnl, wk.fw, wk.fc, wk.nc
REPO = wk.REPO
OUT = wk.OUT
ALPHA = 0.05
K_FAMILY = 3  # Q1 overall weeks 1-12, Q2 late (gpmin >= N), Q3 early (gpmin < N)
POWER_Z = 0.8416212335729143
NET_RETURN_SD = 0.96  # SD of a fee-netted 1-unit bet near a 52-cent ask (MDE only)
W3_LAST_WEEK13_DATE = (
    "2026-11-25"  # W3 Eastern dates <= this are ESPN week 13; 2026-11-26 (Thanksgiving) is 14
)
N_SHUFFLE = 10
MIN_CELL = 30
CODE_FILES = (HERE / "weekly.py", Path(__file__).resolve())


# ================================================================================================ pins
def pins() -> dict[str, Any]:
    d = json.loads(wk.DISCOVERY.read_text(encoding="utf-8"))
    return {
        "form": d["chosen_form"],
        "beta": d["chosen_beta_ref_2017_2025"],
        "beta_v5": d["chosen_beta_v5_ref_2017_2025"],
        "N": int(d["n_history"]["N"]),
        "loso": d["loso_v71"],
        "loso_v5": d["loso_v5"],
        "slope_ref": d["gap_week_slope_ref"],
        "slope_by_season": d["gap_week_slope_by_season"],
        "by_week_ref": d["by_week_ref"],
        "by_gp_ref": {k: v["gap_v71"].get("estimate") for k, v in d["by_gpmin_ref"].items()},
    }


def pi_check(r: float, entry: Mapping[str, Any], level: float) -> dict[str, Any]:
    """Is a 2026 subset residual ``r`` inside the prior seasons' prediction interval at ``level``?"""
    k, sd, mu = entry["n_seasons"], entry["sd_residual"], entry["mean_residual"]
    if not (k >= 3 and math.isfinite(sd) and math.isfinite(r)):
        return {"verdict": "n/a"}
    hw = wk.t_quantile(1 - (1 - level) / 2, k - 1) * sd * math.sqrt(1 + 1 / k)
    lo, hi = mu - hw, mu + hw
    verdict = "WITHIN-PRIOR" if lo <= r <= hi else ("ABOVE-PRIOR" if r > hi else "BELOW-PRIOR")
    z = (r - mu) / sd if sd > 0 else math.nan
    return {"pi": [lo, hi], "half_width": hw, "verdict": verdict, "z_vs_prior": z, "level": level}


def first_indistinguishable_week(inside: Mapping[int, bool]) -> int | None:
    """w* = the smallest week w such that the tail [w', 12] is inside the prior PI for every w' >= w."""
    weeks = sorted(inside)
    for w in weeks:
        if all(inside[v] for v in weeks if v >= w):
            return w
    return None


# ================================================================================================ 2026 frames
class UnionFind:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, a: str) -> str:
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: str, b: str) -> None:
        self.p[self.find(a)] = self.find(b)


def conf_components(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]]) -> UnionFind:
    """Conferences as connected components of the 2026 cohort's conference games (team ids; schedule only)."""
    uf = UnionFind()
    for r in rows:
        if (meta.get(r["event_id"]) or {}).get("is_conf"):
            uf.union(str(r["home_id"]), str(r["away_id"]))
    return uf


def frame_w2(prep: Any) -> dict[str, Any]:
    f = ch.w2_frame(prep)
    rows = f["rows"]
    n = len(rows)
    hsl = f["hsl"]
    pr = f["c"]["pr"]
    pc_raw = np.array(
        [fc.cover_prob(pr["pmf"][i], -hsl[i]) if np.isfinite(hsl[i]) else np.nan for i in range(n)]
    )
    return {
        "eid": np.array([r["event_id"] for r in rows]),
        "window": np.array(["W2"] * n),
        "season": np.full(n, 2026),
        "week": np.array([int(r["week"]) for r in rows]),
        "post": np.zeros(n, bool),
        "date": np.array([nc.eastern_date(r["start_utc"]) for r in rows]),
        "fcs": np.array([bool(r["is_fcs"]) for r in rows]),
        "conf": np.array([bool(prep.meta[r["event_id"]]["is_conf"]) for r in rows]),
        "gp": np.array([min(r["home_games"], r["away_games"]) for r in rows], dtype=float),
        "v71": np.asarray(f["cand"]["mu"], float),
        "v5": np.asarray(f["served"]["mu"], float),
        "close": -np.asarray(hsl, float),
        "pc_v71": pc_raw,
        "pc_cand": np.asarray(f["cand"]["p_cover"], float),
        "pc_v5": np.asarray(f["served"]["p_cover"], float),
        "ph_v71": np.asarray(f["cand"]["p_home"], float),
        "ph_v5": np.asarray(f["served"]["p_home"], float),
        "_c": f["c"],
    }


def frame_w3(uf: UnionFind) -> dict[str, Any]:
    f = ch.w3_frame()
    rows = f["rows"]
    n = len(rows)
    sched = {str(g["event_id"]): g for g in ch.schedule_window(Path(fc.runtime_paths().runtime_root))}
    known = set(uf.p)
    conf, unknown = [], 0
    for r in rows:
        g = sched.get(str(r["event_id"])) or {}
        h, a = str(g.get("home_id")), str(g.get("away_id"))
        if h in known and a in known:
            conf.append(uf.find(h) == uf.find(a))
        else:
            unknown += 1
            conf.append(False)
    hsl = f["hsl"]
    pr = f["c"]["pr"]
    dates = f["dates"]
    return {
        "eid": f["ids"],
        "window": np.array(["W3"] * n),
        "season": np.full(n, 2026),
        "week": np.array([wk.W3_WEEK if d <= W3_LAST_WEEK13_DATE else wk.W3_WEEK + 1 for d in dates]),
        "post": np.zeros(n, bool),
        "date": dates,
        "fcs": np.array([bool(r["is_fcs"]) for r in rows]),
        "conf": np.array(conf),
        "gp": np.array([min(r["home_games"], r["away_games"]) for r in rows], dtype=float),
        "v71": np.asarray(f["cand"]["mu"], float),
        "v5": np.asarray(f["served"]["mu"], float),
        "close": -np.asarray(hsl, float),
        "pc_v71": np.array(
            [fc.cover_prob(pr["pmf"][i], -hsl[i]) if np.isfinite(hsl[i]) else np.nan for i in range(n)]
        ),
        "pc_cand": np.asarray(f["cand"]["p_cover"], float),
        "pc_v5": np.full(n, np.nan),  # the served model has no probability at the capture line
        "ph_v71": np.asarray(f["cand"]["p_home"], float),
        "ph_v5": np.asarray(f["served"]["p_home"], float),
        "_c": f["c"],
        "_served_probs": {r["event_id"]: {(a, b, c): p for a, b, c, p in r["served"]["probs"]} for r in rows},
        "_conf_unknown": unknown,
    }


def with_y(f: Mapping[str, Any], outcomes: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    g = dict(f)
    g["y"] = np.array([(outcomes.get(e) or {}).get("margin", np.nan) for e in f["eid"]], dtype=float)
    return g


# ================================================================================================ PnL keys
def served_prob(sp: Mapping[tuple, float], market: str, sel: str, line: float | None) -> float | None:
    """The served champion's probability at the key's contract (opposite contract at the same line if needed);
    same lookup as challenger.pnl_block."""
    ps = sp.get((market, sel, line if market != "moneyline" else None))
    if ps is None and market == "spread" and line is not None:
        other = {"home": "away", "away": "home"}[sel]
        q = sp.get((market, other, -line))
        ps = None if q is None else 1 - q
    return ps


def spread_decisions(
    prep: Any, frames: Sequence[Mapping[str, Any]], served_w2: Mapping[str, Mapping[tuple, float]]
) -> list[dict[str, Any]]:
    """Outcome-free: every first-sighting spread key on a frame event, and whether each rule bets it."""
    pos = {}
    for fi, f in enumerate(frames):
        for i, e in enumerate(f["eid"]):
            pos[str(e)] = (fi, i)
    out = []
    for k in pnl.key_rows(prep, per_model=False):
        e = str(k["event_id"])
        if k["market"] != "spread" or e not in pos:
            continue
        fi, i = pos[e]
        f = frames[fi]
        ask = float(k["ask"])
        hurdle = ask + float(fc.taker_fee(ask))
        p_raw = pnl.contract_prob(f["_c"]["pr"], i, "spread", k["sel"], k["cline"])
        p_cand = ch.cand_contract_prob(f["_c"], i, "spread", k["sel"], k["cline"])
        sp = f["_served_probs"].get(e, {}) if "_served_probs" in f else served_w2.get(e, {})
        p_srv = served_prob(sp, "spread", k["sel"], k["cline"])
        out.append(
            {
                "key": k,
                "event_id": e,
                "window": str(f["window"][i]),
                "week": int(f["week"][i]),
                "gp": float(f["gp"][i]),
                "bet": {
                    "served": p_srv is not None and p_srv >= hurdle,
                    "v71_raw": math.isfinite(p_raw) and p_raw >= hurdle,
                    "candidate": math.isfinite(p_cand) and p_cand >= hurdle,
                },
            }
        )
    return out


def week_bucket(w: int) -> str:
    return (
        "weeks 1-4"
        if w <= 4
        else ("weeks 5-8" if w <= 8 else ("weeks 9-12" if w <= 12 else "weeks 13-14 (W3)"))
    )


# ================================================================================================ the analysis
def analyse(
    f2: Mapping[str, Any],
    f3: Mapping[str, Any],
    decisions: Sequence[Mapping[str, Any]],
    outcomes: Mapping[str, Mapping[str, float]],
    p: Mapping[str, Any],
    *,
    synthetic: bool,
) -> dict[str, Any]:
    t0 = time.time()
    N = p["N"]
    a2, a3 = with_y(f2, outcomes), with_y(f3, outcomes)
    L2, L3 = wk.losses_of(a2), wk.losses_of(a3)
    exp2 = wk.predict(p["form"], p["beta"], a2)
    exp3 = wk.predict(p["form"], p["beta"], a3)
    exp2_v5 = wk.predict(p["form"], p["beta_v5"], a2)
    d2, d3 = a2["date"], a3["date"]
    res: dict[str, Any] = {"synthetic": synthetic, "N": N, "form": p["form"]}

    # --- reproduction gate (W2 numbers of the addendum-3 accuracy read)
    lined = L2["lined"]
    rep = {
        "v71_mae_all": wk.mean(L2["abs_v71"]),
        "v5_mae_all": wk.mean(L2["abs_v5"]),
        "close_mae_lined": wk.mean(L2["abs_close"][lined]),
        "gap_lined": wk.mean(L2["gap_v71"][lined]),
        "n_all": len(a2["eid"]),
        "n_lined": int(lined.sum()),
    }
    target = {"v71_mae_all": 12.93, "v5_mae_all": 13.74, "close_mae_lined": 11.87}
    rep["ok"] = synthetic or (
        all(abs(rep[k] - v) <= 0.006 for k, v in target.items())
        and rep["n_all"] == 764
        and rep["n_lined"] == 747
    )
    res["reproduction"] = rep

    # --- weekly table
    weekly = {}
    for w in sorted(set(a2["week"].tolist())) + [wk.W3_WEEK, wk.W3_WEEK + 1]:
        src = (a2, L2, exp2, d2) if w <= wk.MAX_WEEK_2026 else (a3, L3, exp3, d3)
        a, L, ex, dd = src
        m = (a["week"] == w) & L["lined"] & np.isfinite(a["y"])
        if not m.any():
            continue
        blk = wk.block(a, L, m, dd)
        blk["expected_gap"] = wk.mean(ex[m])
        blk["excess"] = wk.mean(L["gap_v71"][m] - ex[m])
        blk["median_gpmin"] = float(np.median(a["gp"][m]))
        cell = p["loso"].get(f"week_{w}")
        if cell:
            blk["excess_vs_prior"] = pi_check(blk["excess"], cell, 0.95)
            raw = list(cell["raw_gap_by_season"].values())
            g = blk["gap_v71"]["estimate"]
            blk["prior_same_week_gap"] = {
                "mean": float(np.mean(raw)),
                "min": float(min(raw)),
                "max": float(max(raw)),
                "n_seasons": len(raw),
                "rank_2026_of_10_high_is_worst": 1 + sum(1 for x in raw if x > g),
            }
        blk["window"] = "W2" if w <= wk.MAX_WEEK_2026 else "W3 (fresh; pre-kickoff capture line; PROVISIONAL)"
        # a cell far smaller than the prior ~50-game week cells (2026 week 7: the 10-17 slate is not in the
        # cohort) is not comparable with the week-cell PI
        blk["cell_comparable"] = bool(m.sum() >= MIN_CELL)
        weekly[str(w)] = blk
    res["weekly"] = weekly

    # --- pinned family: Q1 overall weeks 1-12, Q2 late (gpmin >= N), Q3 early (gpmin < N); Bonferroni K = 3
    reg = lined & np.isfinite(a2["y"]) & (a2["week"] <= wk.MAX_WEEK_2026)
    subs = {
        "Q1_all_w1_12": ("all_w1_12", reg),
        "Q2_late_gp_ge_N": ("late_gp_ge_N", reg & (a2["gp"] >= N)),
        "Q3_early_gp_lt_N": ("early_gp_lt_N", reg & (a2["gp"] < N)),
        "fbs_fbs_w1_12": ("fbs_fbs_w1_12", reg & ~a2["fcs"]),
        "late_gp_ge_N_fbs_fbs": ("late_gp_ge_N_fbs_fbs", reg & (a2["gp"] >= N) & ~a2["fcs"]),
    }
    fam = {}
    for name, (key, m) in subs.items():
        r = wk.mean(L2["gap_v71"][m] - exp2[m])
        r5 = wk.mean(L2["gap_v5"][m] - exp2_v5[m])
        fam[name] = {
            "n_lined": int(m.sum()),
            "gap_v71": wk.ci(L2["gap_v71"][m], d2[m]),
            "expected_gap": wk.mean(exp2[m]),
            "excess": r,
            "excess_ci95_date": wk.ci(L2["gap_v71"][m] - exp2[m], d2[m]),
            "pi95": pi_check(r, p["loso"][key], 0.95),
            "pi_bonferroni": pi_check(r, p["loso"][key], 1 - ALPHA / K_FAMILY),
            "prior_raw_gap_by_season": p["loso"][key]["raw_gap_by_season"],
            "v5_engine": {
                "gap": wk.mean(L2["gap_v5"][m]),
                "expected": wk.mean(exp2_v5[m]),
                "excess": r5,
                "pi95": pi_check(r5, p["loso_v5"][key], 0.95),
            },
            "confirmatory": name.startswith("Q"),
        }
        if name.startswith("Q"):
            fam[name]["verdict"] = fam[name]["pi_bonferroni"]["verdict"]
    res["family"] = fam
    # decomposition of the total weeks 1-12 excess into early (gpmin < N) and late games (sum of per-game excess)
    tot = float(np.nansum((L2["gap_v71"] - exp2)[reg]))
    res["excess_decomposition"] = {
        lab: {
            "n": int(mm.sum()),
            "sum_excess_points": float(np.nansum((L2["gap_v71"] - exp2)[mm])),
            "share_of_total": float(np.nansum((L2["gap_v71"] - exp2)[mm])) / tot if tot else None,
        }
        for lab, mm in (("early gpmin < N", reg & (a2["gp"] < N)), ("late gpmin >= N", reg & (a2["gp"] >= N)))
    }

    # --- tails and w*
    tails, inside = {}, {}
    for w in range(1, wk.MAX_WEEK_2026 + 1):
        m = reg & (a2["week"] >= w)
        r = wk.mean(L2["gap_v71"][m] - exp2[m])
        chk = pi_check(r, p["loso"][f"tail_w{w}_12"], 0.95)
        tails[str(w)] = {"n_lined": int(m.sum()), "gap": wk.mean(L2["gap_v71"][m]), "excess": r, **chk}
        inside[w] = chk["verdict"] == "WITHIN-PRIOR"
    res["tails"] = tails
    res["w_star"] = first_indistinguishable_week(inside)

    # --- trend
    m = reg
    sl = wk.gap_week_slope(L2["gap_v71"][m], a2["week"][m])
    rng = np.random.default_rng(wk.SEED)
    ud = np.unique(d2[m])
    gi, wi, di = L2["gap_v71"][m], a2["week"][m], d2[m]
    by_d = {d: np.where(di == d)[0] for d in ud}
    boots = []
    for _ in range(2000):
        ix = np.concatenate([by_d[d] for d in rng.choice(ud, len(ud), replace=True)])
        boots.append(wk.gap_week_slope(gi[ix], wi[ix]))
    sref = p["slope_ref"]
    res["trend"] = {
        "slope_2026_points_per_week": sl,
        "ci95_date": [float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))],
        "prior_ref_mean": sref["mean"],
        "prior_ref_sd": sref["sd"],
        "prior_by_season": p["slope_by_season"],
        "z_vs_prior": (sl - sref["mean"]) / sref["sd"],
    }

    # --- games-played and class tables (2026 W2)
    by_gp = {}
    for lo, hi in wk.GP_BUCKETS:
        mm = reg & (a2["gp"] >= lo) & (a2["gp"] <= hi)
        if mm.any():
            b = wk.block(a2, L2, mm, d2)
            b["expected_gap"] = wk.mean(exp2[mm])
            b["prior_ref_gap"] = p["by_gp_ref"].get(wk.gp_bucket(lo))
            by_gp[wk.gp_bucket(lo)] = b
    res["by_gpmin"] = by_gp
    by_class = {}
    for lab, mm in (
        ("FBS-FBS", ~a2["fcs"]),
        ("FBS-FCS", a2["fcs"]),
        ("conference", a2["conf"]),
        ("non-conference", ~a2["conf"]),
        ("FBS-FBS non-conference", ~a2["fcs"] & ~a2["conf"]),
    ):
        by_class[lab] = {
            "all": wk.block(a2, L2, reg & mm, d2),
            "weeks_1_4": wk.block(a2, L2, reg & mm & (a2["week"] <= 4), d2),
            "weeks_5_12": wk.block(a2, L2, reg & mm & (a2["week"] >= 5), d2),
            "expected_all": wk.mean(exp2[reg & mm]),
        }
    res["by_class"] = by_class

    # --- late vs early accuracy (served v5.2 engine / v7.1 / candidate = v7.1 margin + V6 cover) and paired diffs
    acc_tab = {}
    for lab, a, L, mm, dd in (
        ("early gpmin < N (W2)", a2, L2, np.isfinite(a2["y"]) & (a2["gp"] < N), d2),
        ("late gpmin >= N (W2)", a2, L2, np.isfinite(a2["y"]) & (a2["gp"] >= N), d2),
        ("all W2", a2, L2, np.isfinite(a2["y"]), d2),
        ("W3 fresh (gpmin >= N)", a3, L3, np.isfinite(a3["y"]) & (a3["gp"] >= N), d3),
    ):
        if not mm.any():
            continue
        b = wk.block(a, L, mm, dd)
        b["v71_mae_all_games"] = wk.mean(L["abs_v71"][mm])
        b["v5_mae_all_games"] = wk.mean(L["abs_v5"][mm])
        b["served_minus_v71_mae"] = wk.ci(L["abs_v5"][mm] - L["abs_v71"][mm], dd[mm])
        if "cb_v5" in L:
            b["cover_brier_served_minus_cand"] = wk.ci(L["cb_v5"][mm] - L["cb_cand"][mm], dd[mm])
            b["cover_brier_v71_minus_cand"] = wk.ci(L["cb_v71"][mm] - L["cb_cand"][mm], dd[mm])
            b["n_cover"] = int(np.isfinite(L["cb_cand"][mm]).sum())
        # ML Brier (added before the read; candidate P(home win) = v7.1's)
        yw = (a["y"] > 0).astype(float)
        okm = mm & (a["y"] != 0)
        bv71 = np.where(okm & np.isfinite(a["ph_v71"]), (a["ph_v71"] - yw) ** 2, np.nan)
        bv5 = np.where(okm & np.isfinite(a["ph_v5"]), (a["ph_v5"] - yw) ** 2, np.nan)
        b["ml_brier_v71"] = wk.mean(bv71)
        b["ml_brier_v5"] = wk.mean(bv5)
        b["ml_brier_served_minus_v71"] = wk.ci(bv5 - bv71, dd)
        acc_tab[lab] = b
    res["late_vs_early_accuracy"] = acc_tab

    # --- spread PnL (1U, first-sighting key, real ask, fee-netted) by rule x subset (descriptive)
    graded = []
    for dcs in decisions:
        g = pnl.graded(dcs["key"], outcomes)
        if g is not None:
            graded.append((dcs, g))
    pnl_tab: dict[str, dict[str, Any]] = defaultdict(dict)
    for rule in ("served", "v71_raw", "candidate"):
        for lab, sel in (
            ("early gpmin < N", lambda d: d["window"] == "W2" and d["gp"] < N),
            ("late gpmin >= N", lambda d: d["window"] == "W2" and d["gp"] >= N),
            ("W3 fresh", lambda d: d["window"] == "W3"),
            ("late incl. W3", lambda d: d["gp"] >= N),
            ("all", lambda d: True),
        ):
            bets = [g for d, g in graded if d["bet"][rule] and sel(d)]
            pnl_tab[rule][lab] = pnl.summary(bets)
        for wb in ("weeks 1-4", "weeks 5-8", "weeks 9-12", "weeks 13-14 (W3)"):
            bets = [g for d, g in graded if d["bet"][rule] and week_bucket(d["week"]) == wb]
            pnl_tab[rule][wb] = pnl.summary(bets)
    res["spread_pnl"] = {"keys_graded": len(graded), "rules": dict(pnl_tab)}

    # --- shuffled-outcome plumbing: derange v7.1 margins within week (W2); pass = deranged v7.1 still beats
    # the served engine on margin MAE with a one-sided 97.5% lower bound above 0
    ok = np.isfinite(a2["y"])
    trials = []
    for seed in range(N_SHUFFLE):
        perm = fw.within_week_derangement(a2["week"].astype(str), ok, np.random.default_rng(100 + seed))
        dv = np.abs(a2["y"] - a2["v5"]) - np.abs(a2["y"] - a2["v71"][perm])
        s = fc.summarise(dv[ok], d2[ok], two_sided=False, alpha=0.025)
        trials.append({"seed": 100 + seed, "estimate": s["estimate"], "pass": s["lower_bound_at_alpha"] > 0})
    share = sum(t["pass"] for t in trials) / len(trials)
    res["shuffle"] = {
        "trials": trials,
        "pass_share": share,
        "status": "LEAK_SUSPECT" if share > 0.10 else "OK",
    }
    res["n"] = {
        "W2": len(a2["eid"]),
        "W3": int(np.isfinite(a3["y"]).sum()),
        "W3_conf_unknown": f3.get("_conf_unknown"),
    }
    res["status"] = "OK" if rep["ok"] and res["shuffle"]["status"] == "OK" else "STOP"
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ================================================================================================ addendum
def build_rule() -> dict[str, Any]:
    ok3, sha3 = acc.rule_sha()
    ok4, sha4 = ch.rule_sha()
    if not (ok3 and ok4):
        raise SystemExit("addendum-3 or addendum-4 does not verify")
    p = pins()
    return {
        "id": "ncaaf-inv-weekly-addendum-1",
        "operator": "2026-11-27 (A): 'check whether the 2026 gap to the close is an early-season problem (weekly "
        "breakdown)'",
        "extends": {"addendum_3_sha256": sha3, "addendum_4_sha256": sha4},
        "revision": "r2 (before any 2026 outcome read; supersedes r1 sha 3e519d55, never read): strictly additive "
        "descriptive items (ML Brier, excess decomposition, week-cell comparability flag); family, expected-gap "
        "form, beta, N, PI levels and gates unchanged",
        "discovery": {
            "file": wk.DISCOVERY.relative_to(REPO).as_posix(),
            "sha256": nc.file_sha256(wk.DISCOVERY),
        },
        "code": {x.relative_to(REPO).as_posix(): nc.file_sha256(x) for x in CODE_FILES},
        "pinned_from_prior_seasons": {
            "expected_gap_form": p["form"],
            "expected_gap_description": wk.FORMS[p["form"]],
            "beta_v71": p["beta"],
            "beta_v5_engine": p["beta_v5"],
            "N_games_of_history": p["N"],
            "N_rule": f"validation window: smallest g in {list(wk.N_CANDIDATES)} with mean gap over gpmin >= g within "
            f"{wk.N_TOLERANCE} points of the gpmin >= {wk.N_PLATEAU_GP} plateau",
            "reference_seasons": list(wk.REF_SEASONS),
            "yardstick": "leave-one-season-out residual SD of each pinned subset (discovery loso_v71 / loso_v5)",
        },
        "definitions": {
            "gap": "|y - v7.1 margin| - |y - close home margin|, lined games",
            "excess": "gap - expected_gap (pinned form and beta)",
            "gpmin": "min(home_games, away_games) of the v7.1 walk row (W3: the production serving row)",
            "subsets": "regular season ESPN weeks 1..12; early gpmin < N; late gpmin >= N; FBS-FBS variants",
            "W3": "fresh games 2026-11-21..11-26 (challenger w3_rows, sha pinned in addendum-4), v7.1 = production "
            "serving path, served = champion as served, line = last ESPN pre-kickoff capture; Eastern dates <= "
            f"{W3_LAST_WEEK13_DATE} are week 13, later week 14; conference flag from the 2026 cohort's conference-game "
            "components (team ids); PROVISIONAL (outcomes already read under addendum-4)",
            "candidate": "ncaaf-research-v71-v6-v7-candidate-261127: margin = v7.1 margin, cover = V6 beta of v7.1",
            "served": "W2: v5.2 = the v5 engine replay (mean, cover at the close); W3: champion as served",
        },
        "family": {
            "members": ["Q1_all_w1_12", "Q2_late_gp_ge_N", "Q3_early_gp_lt_N"],
            "K": K_FAMILY,
            "test": "2026 subset excess vs the prior-season LOSO residual distribution: Student-t prediction interval "
            "mean +/- t(1 - alpha / (2K), k - 1) * sd * sqrt(1 + 1 / k), k = 9 seasons; verdict WITHIN-PRIOR / "
            "ABOVE-PRIOR / BELOW-PRIOR (Bonferroni K = 3); the 95% PI shown alongside",
        },
        "w_star": "the smallest week w such that the 2026 tail excess over weeks [w', 12] is inside its 95% prior PI "
        "for every w' >= w; null = does not become indistinguishable through week 12",
        "descriptive": [
            "weekly table (weeks 1..12 W2, 13..14 W3) with prior same-week raw gap range and 2026 rank",
            "trend: OLS slope of per-game gap on week, date-cluster bootstrap 2000, vs prior per-season slopes",
            "games-played and class tables; v5 engine analogues",
            "late vs early accuracy (margin MAE / RMSE / bias, cover Brier, ML Brier) for served / v7.1 / candidate",
            "excess decomposition: sum of per-game excess over early (gpmin < N) vs late games, weeks 1-12",
            f"week cells with fewer than {MIN_CELL} lined games are flagged not comparable with the week-cell PI",
            (
                "spread PnL: 1 unit per first-sighting verified-quote key, recovered ask, fee 0.07 p (1 - p), bet "
                "when prob - ask - fee >= 0 for served (same rule), v7.1 raw (CONTROL: correction neutral) and "
                "candidate"
            ),
        ],
        "gates": {
            "reproduction": "W2 v7.1 MAE 12.93, v5 engine 13.74, close 11.87 (747 lined), n 764, within 0.006",
            "shuffle": f"within-week derangement of v7.1 margins, {N_SHUFFLE} seeds; STOP if more than 10% show a "
            "one-sided 97.5% lower bound above 0 for served-minus-deranged margin MAE",
        },
        "read": "ONE logged read for this sha in outputs/ncaaf/inv_weekly_261127/read_log.jsonl; opt-in token required",
        "constraints": "no src / config / calibrator / ledger / buyer-state change; runtime DBs read-only; prices in "
        "percent or cents",
    }


def rule_sha() -> tuple[bool, str]:
    sha = nc.canonical_sha256(json.loads(wk.RULE_PATH.read_text(encoding="utf-8")))
    stamp = wk.RULE_SHA_PATH.read_text(encoding="utf-8").split()[0] if wk.RULE_SHA_PATH.exists() else ""
    return sha == stamp, sha


def cmd_rule(_: argparse.Namespace) -> int:
    r = build_rule()
    nc.write_json(wk.RULE_PATH, r)
    sha = nc.canonical_sha256(r)
    wk.RULE_SHA_PATH.write_text(f"{sha}  {wk.RULE_PATH.name}" + chr(10), encoding="utf-8", newline=chr(10))
    print(sha)
    return 0


def cmd_verify_pin(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    r = json.loads(wk.RULE_PATH.read_text(encoding="utf-8"))
    ok = ok and nc.file_sha256(wk.DISCOVERY) == r["discovery"]["sha256"]
    ok = ok and all(nc.file_sha256(REPO / k) == v for k, v in r["code"].items())
    ok = ok and acc.rule_sha()[0] and ch.rule_sha()[0]
    if wk.COVERAGE.exists():
        ok = ok and json.loads(wk.COVERAGE.read_text(encoding="utf-8")).get("rule_sha256") == sha
    print(("OK " if ok else "MISMATCH ") + sha)
    return 0 if ok else 2


def pin_guard() -> str:
    if cmd_verify_pin(argparse.Namespace()) != 0 or not wk.COVERAGE.exists():
        raise SystemExit(2)
    sha = rule_sha()[1]
    rel = [
        x.relative_to(REPO).as_posix() for x in (wk.RULE_PATH, wk.RULE_SHA_PATH, wk.DISCOVERY, wk.COVERAGE)
    ]
    committed = all(fw._git("log", "-1", "--format=%H", "--", x) for x in rel)
    dirty = fw._git("status", "--porcelain", "--", *rel)
    if not committed or dirty:
        print(json.dumps({"committed": committed, "dirty": dirty}), file=sys.stderr)
        raise SystemExit(2)
    return sha


def claim_read(sha: str, log: Path = wk.READ_LOG) -> dict[str, Any]:
    if fw.read_log_has(sha, log):
        raise SystemExit(
            "the weekly-gap read for this addendum sha is already logged; a second read is refused"
        )
    entry = {
        "rule_sha256": sha,
        "read_at_utc": fw.now_iso(),
        "head": fw._git("rev-parse", "HEAD"),
        "what": "inv-weekly addendum-1 read: 2026 W2 cohort outcomes (v5 replay) and W3 local finals",
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


# ================================================================================================ coverage
def cmd_coverage(_: argparse.Namespace) -> int:
    ok, sha = rule_sha()
    if not ok:
        return 2
    p = pins()
    N = p["N"]
    prep = fw.Prep(with_ledger=True)
    f2 = frame_w2(prep)
    uf = conf_components(prep.called, prep.meta)
    f3 = frame_w3(uf)
    # conference-component check on the cohort itself (outcome-free)
    pred_conf = np.array([uf.find(str(r["home_id"])) == uf.find(str(r["away_id"])) for r in prep.called])
    conf_agree = float(np.mean(pred_conf == f2["conf"]))
    dec = spread_decisions(prep, [f2, f3], ch.served_probs_w2(prep))
    lined2 = np.isfinite(f2["close"])
    weeks = {}
    prior_dis = mechanism_prior()
    for w in sorted(set(f2["week"].tolist()) | set(f3["week"].tolist())):
        f = f2 if w <= wk.MAX_WEEK_2026 else f3
        m = (f["week"] == w) & np.isfinite(f["close"])
        weeks[str(w)] = {
            "games": int((f["week"] == w).sum()),
            "lined": int(m.sum()),
            "median_gpmin": float(np.median(f["gp"][f["week"] == w])),
            "share_gp_ge_N": float(np.mean(f["gp"][f["week"] == w] >= N)),
            "mean_abs_v71_minus_close": wk.mean(np.abs(f["v71"][m] - f["close"][m])),
            "mean_abs_v5_minus_close": wk.mean(np.abs(f["v5"][m] - f["close"][m])),
            "sd_v71_minus_close": float(np.std(f["v71"][m] - f["close"][m], ddof=1)) if m.sum() > 2 else None,
            "prior_mean_abs_v71_minus_close": prior_dis.get(str(w), {}).get("abs_v71"),
            "prior_sd_v71_minus_close": prior_dis.get(str(w), {}).get("sd_v71"),
            "prior_mean_abs_v5_minus_close": prior_dis.get(str(w), {}).get("abs_v5"),
        }
    reg = lined2 & (f2["week"] <= wk.MAX_WEEK_2026)
    fam = {}
    for name, key, m in (
        ("Q1_all_w1_12", "all_w1_12", reg),
        ("Q2_late_gp_ge_N", "late_gp_ge_N", reg & (f2["gp"] >= N)),
        ("Q3_early_gp_lt_N", "early_gp_lt_N", reg & (f2["gp"] < N)),
    ):
        e = p["loso"][key]
        hw = (
            wk.t_quantile(1 - ALPHA / (2 * K_FAMILY), e["n_seasons"] - 1)
            * e["sd_residual"]
            * math.sqrt(1 + 1 / e["n_seasons"])
        )
        exp = wk.predict(p["form"], p["beta"], f2)
        fam[name] = {
            "n_lined": int(m.sum()),
            "expected_gap_2026_composition": wk.mean(exp[m]),
            "mde_points_bonferroni_pi_half_width": hw,
            "prior_reference_seasons": e["n_seasons"],
        }
    proxy = ch.mdes_from_w1()["margin_abs"]
    late_n = int((f2["gp"] >= N).sum())
    early_n = int((f2["gp"] < N).sum())
    bets: Counter[str] = Counter()
    for d in dec:
        sub = "W3" if d["window"] == "W3" else ("late" if d["gp"] >= N else "early")
        bets[f"keys {sub}"] += 1
        for rule, b in d["bet"].items():
            if b:
                bets[f"{rule} {sub}"] += 1
    roi_mde = {k: 100 * (fc.z(0.975) + POWER_Z) * NET_RETURN_SD / math.sqrt(v) for k, v in bets.items() if v}
    out = {
        "id": "ncaaf-inv-weekly-coverage-261127",
        "as_of_utc": fw.now_iso(),
        "outcome_free": True,
        "rule_sha256": sha,
        "N": N,
        "W2_games": len(f2["eid"]),
        "W2_lined": int(lined2.sum()),
        "W3_games": len(f3["eid"]),
        "W3_lined": int(np.isfinite(f3["close"]).sum()),
        "W3_conf_unknown_teams_games": f3["_conf_unknown"],
        "conf_component_agreement_W2": conf_agree,
        "weeks": weeks,
        "weeks_with_median_gpmin_ge_N": [w for w, d in weeks.items() if d["median_gpmin"] >= N],
        "family_mde": fam,
        "late_vs_v52_margin_mae_mde": {
            "late_n": late_n,
            "early_n": early_n,
            "mde_late": (fc.z(0.975) + POWER_Z) * proxy["sd"] * proxy["deff_week"] / math.sqrt(late_n),
            "mde_early": (fc.z(0.975) + POWER_Z)
            * proxy["sd"]
            * proxy["deff_week"]
            / math.sqrt(max(early_n, 1)),
            "proxy": "W1 (phase-1 holdout) per-game SD and week design effect of served-minus-candidate margin MAE",
        },
        "spread_keys_and_bets": dict(sorted(bets.items())),
        "spread_roi_mde_pct_points": dict(sorted(roi_mde.items())),
        "insufficient_n_note": "every PnL row is DESCRIPTIVE: ROI MDE is tens of points at these n",
    }
    nc.write_json(wk.COVERAGE, out)
    print(json.dumps({k: v for k, v in out.items() if k != "weeks"}, indent=1))
    return 0


def mechanism_prior() -> dict[str, dict[str, float]]:
    """Outcome-free prior reference: mean |v7.1 - close|, its SD and mean |v5 - close| per week, 2017-2025."""
    f = wk.prior_frame()
    f.pop("_audit")
    out = {}
    ref = np.isin(f["season"], wk.REF_SEASONS) & ~f["post"] & np.isfinite(f["close"])
    for w in range(1, 15):
        m = ref & (f["week"] == w)
        out[str(w)] = {
            "abs_v71": wk.mean(np.abs(f["v71"][m] - f["close"][m])),
            "sd_v71": float(np.std(f["v71"][m] - f["close"][m], ddof=1)),
            "abs_v5": wk.mean(np.abs(f["v5"][m] - f["close"][m])),
        }
    return out


# ================================================================================================ dryrun / run
def _inputs(prep: Any) -> tuple[dict, dict, list]:
    f2 = frame_w2(prep)
    f3 = frame_w3(conf_components(prep.called, prep.meta))
    dec = spread_decisions(prep, [f2, f3], ch.served_probs_w2(prep))
    return f2, f3, dec


def strip(res: Any) -> Any:
    if isinstance(res, dict):
        return {k: strip(v) for k, v in res.items() if not str(k).startswith("_")}
    if isinstance(res, list):
        return [strip(v) for v in res]
    if isinstance(res, float) and not math.isfinite(res):
        return None
    if isinstance(res, np.generic):
        return strip(res.item())
    return res


def cmd_dryrun(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    if str(out).lower().startswith(str((REPO / "outputs").resolve()).lower()):
        return 2
    prep = fw.Prep(with_ledger=True)
    f2, f3, dec = _inputs(prep)
    oc = fw.synthetic_outcomes(prep, args.seed)
    rng = np.random.default_rng(args.seed)
    for i, e in enumerate(f3["eid"]):
        oc[str(e)] = {"margin": float(round(f3["v71"][i] + rng.normal(0, 14))), "total": 50.0}
    res = analyse(f2, f3, dec, oc, pins(), synthetic=True)
    out.mkdir(parents=True, exist_ok=True)
    nc.write_json(out / "result.json", strip(res))
    print(
        json.dumps(
            {
                "status": res["status"],
                "w_star": res["w_star"],
                "shuffle": res["shuffle"]["pass_share"],
                "family": {k: v.get("verdict") for k, v in res["family"].items()},
            },
            indent=1,
        )
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    fc.require_opt_in(args.opt_in)
    sha = pin_guard()
    prep = fw.Prep(with_ledger=True)
    f2, f3, dec = _inputs(prep)
    entry = claim_read(sha)
    oc, o_audit = fc.forward_outcomes(list(f2["eid"]), opt_in=args.opt_in)
    scores, s_audit = fc.forward_scores(opt_in=args.opt_in)
    w3 = set(map(str, f3["eid"]))
    outcomes = dict(oc)
    for e, s in scores.items():
        if e in w3:
            outcomes[e] = {"margin": s["margin"], "total": s["total"]}
    res = analyse(f2, f3, dec, outcomes, pins(), synthetic=False)
    res.update(rule_sha256=sha, read=entry, outcome_audit=o_audit, score_audit=s_audit)
    nc.write_json(wk.RESULT, strip(res))
    print(
        json.dumps(
            {
                "status": res["status"],
                "w_star": res["w_star"],
                "reproduction": res["reproduction"],
                "family": {k: v.get("verdict") for k, v in res["family"].items()},
            },
            indent=1,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rule").set_defaults(fn=cmd_rule)
    sub.add_parser("verify-pin").set_defaults(fn=cmd_verify_pin)
    sub.add_parser("coverage").set_defaults(fn=cmd_coverage)
    d = sub.add_parser("dryrun")
    d.add_argument("--out", required=True)
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(fn=cmd_dryrun)
    r = sub.add_parser("run")
    r.add_argument("--opt-in", dest="opt_in", default=None)
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
