"""ncaab-research-model-261127: one standalone NCAAB research model (quick 261127-ncaab-focus). NOT served, NOT in
production.yaml, never wired into src/.

Components (every coefficient frozen on <= 2025-26 only; chosen on phase-1 validation 2023-12-18 .. 2025-02-09):

    total     mean = served v6 mean + bc ridge (N1 four factors, N3 shot profile, N5 tempo), whose intercept IS the
              frozen A1 shift -1.79 (outputs/ncaab/challenger_261127/total_v6_bc_candidate.json); SD chosen below.
    spread    mean = served v7 mean + bc ridge (V7 3P%/FT% regression, N1) (spread_v7_bc_exploratory.json); SD
              chosen below, so cover probabilities come from a fitted predictive distribution instead of the phase-1
              V10 beta shrink (which compressed every 2026-27 probability into 49-53%: the over-shrink defect).
    moneyline M6_line_hetero: margin ~ N(L + c + w (served mu - L), s(|L|, early28, neutral, log days)), L = the
              point-in-time spread v7 line (outputs/ncaab/inv_calibration_261127/frozen_calibrators.json).

SD candidates per market (K_sd = 3 per market): SD0 the served scale/dist at the corrected mean; SD1 one normal
sigma; SD2 heteroscedastic normal, log sigma linear in (|line| or total level, early28, neutral, log days since
opener) (the calib._cov covariates). Fit on the phase-1 train window, chosen by validation log-loss at the line, the
chosen form then refit on every <= 2025-26 row for the frozen model (the M6 convention).

Stages:
    python model.py fit        # prior seasons only -> outputs/ncaab/focus_261127/model_fit.json
    python model.py pin        # spec JSON + LF sha256 stamp (commit BEFORE any 2026-27 outcome is read)
    python model.py verify-pin
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, datetime
from typing import Any

import focus_common as c
import numpy as np
import pandas as pd

fw, fp, ev, core = c.fw, c.fp, c.ev, c.core

FIT_PATH = c.OUT / "model_fit.json"
SPEC_PATH = c.HERE / "model_spec_261127.json"
SPEC_STAMP = c.HERE / "model_spec_261127.sha256"
SPEC_REL = "scripts/ncaab_research/focus_261127/model_spec_261127.json"
SPEC_STAMP_REL = "scripts/ncaab_research/focus_261127/model_spec_261127.sha256"
CAL_ARTS = c.REPO / "outputs" / "ncaab" / "inv_calibration_261127" / "frozen_calibrators.json"
ENS_FITS = c.REPO / "outputs" / "ncaab" / "inv_ensemble_261127" / "frozen_fits.json"
CHAL = c.REPO / "outputs" / "ncaab" / "challenger_261127"
BC_ART = {"total": CHAL / "total_v6_bc_candidate.json", "spread": CHAL / "spread_v7_bc_exploratory.json"}
SD_SPECS = ("SD0_served", "SD1_const", "SD2_hetero", "LA_line_hetero")
CENTRED = ("SD0_served", "SD1_const", "SD2_hetero")  # centred on the research mean (no line anchoring)
TRIM_MADS = 6.0
OPENER_2027 = fw.SEASON_2027_FIRST_DAY
EARLY_DAYS = 28

# bet-rule grid (K stated in the spec): t on p_side - ask - fee, price band on the ask, daily cap = top-N by edge
T_GRID = (0.0, 0.02, 0.04)
BAND_GRID = ("all", "35_65")
CAP_GRID = (None, 10)
PRICE_BAND = (0.35, 0.65)
PROXY_ASK = 0.51
ML_PROXY_PAD = 0.01
MIN_BETS = {"prior": 100, "dev": 15}

EXCLUDED = {
    "player_features": "no pinned prior-season validation gain with CI above 0 (outputs/ncaab/daily_261127/"
    "players_discovery.json: spread N8 +0.016, N7 +0.006, total V9 +0.041, SC +0.0005, none with a validation CI "
    "excluding 0; SC holdout significantly worse)",
    "carry_over_grid": "the bracketed extended grid (total lam0 8) validated only against served alone "
    "(outputs/ncaab/daily_261127/carryover_discovery.json), not against served + bc, and it is a ratings rebuild, not "
    "an adjustment; its predecessor read 0.21 MAE worse on 2026-27 (ncaab_inv_ratings_261127.md). Early season is "
    "handled instead by the early28 / log-days terms in the SD and in M6.",
    "v10_beta_shrink": "replaced: compresses every 2026-27 cover/over probability to 49-53% (p sd 0.008 on 407 "
    "decision points), so no edge rule can fire",
    "cbbd_referees_coaches_injuries": "data not held locally (no 2026-27 CBBD cache, no officials or dated injuries)",
}


# ============================================================================================ shared numerics
def cov(L: np.ndarray, early: np.ndarray, neutral: np.ndarray, dso: np.ndarray, market: str) -> np.ndarray:
    """calib._cov covariates (buildable for prior and 2026-27 rows)."""
    L = np.asarray(L, float)
    size = np.abs(L) / 10.0 if market != "total" else (L - 143.0) / 10.0
    ldso = np.log1p(np.clip(np.asarray(dso, float), 0, None)) - 4.0
    return np.column_stack(
        [np.ones(len(L)), size, np.asarray(early, float), np.asarray(neutral, float), ldso]
    )


def _trim(y: np.ndarray) -> np.ndarray:
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med))
    return np.abs(y - med) <= TRIM_MADS * mad


def _la_spec(market: str) -> Any:
    import calib

    return {x.sid: x for x in calib.spec_list(market)}["C6_line_hetero"]


def _la_frame(mu: np.ndarray, d: pd.DataFrame, market: str) -> pd.DataFrame:
    """calib layout for the line-anchored form on the RESEARCH mean: N(L + c + w (mu_r - L), s(covariates))."""
    return pd.DataFrame({"mu": np.asarray(mu, float), "L": d["L"].to_numpy(float),
                         "actual": d["actual"].to_numpy(float) if "actual" in d else np.zeros(len(d)),
                         "early": d["early"].to_numpy(float), "neutral": d["neutral"].to_numpy(float),
                         "dso": d["dso"].to_numpy(float), "p_served": np.full(len(d), np.nan),
                         "o": d["o"].to_numpy(float) if "o" in d else np.full(len(d), np.nan)})  # fmt: skip


def fit_la(d: pd.DataFrame, market: str) -> dict[str, Any]:
    import calib

    return calib.fit_spec(_la_spec(market), _la_frame(d["mu_r"], d, market))


def predict_la(
    fit: dict[str, Any], mu_r: np.ndarray, d: pd.DataFrame, market: str
) -> tuple[np.ndarray, np.ndarray]:
    import calib

    p, point = calib.predict_spec(_la_spec(market), fit, _la_frame(mu_r, d, market))
    return p, point


def fit_sd(kind: str, resid: np.ndarray, Z: np.ndarray) -> dict[str, Any]:
    from scipy import optimize

    keep = _trim(resid)
    r, Zk = resid[keep], Z[keep]
    if kind == "SD1_const":
        return {"sigma": float(math.sqrt(np.mean((r - r.mean()) ** 2) + r.mean() ** 2)), "n_fit": len(r)}
    g0 = np.zeros(Z.shape[1])
    g0[0] = math.log(r.std())

    def nll(g: np.ndarray) -> float:
        s = np.exp(np.clip(Zk @ g, -5, 5))
        return float((np.log(s) + 0.5 * (r / s) ** 2).sum())

    res = optimize.minimize(nll, g0, method="L-BFGS-B")
    return {"gamma": res.x.tolist(), "converged": bool(res.success), "n_fit": len(r)}


def sd_of(kind: str, fit: dict[str, Any], Z: np.ndarray, served_scale: np.ndarray) -> tuple[np.ndarray, str]:
    if kind == "SD0_served":
        return np.asarray(served_scale, float), "served"
    if kind == "SD1_const":
        return np.full(len(Z), fit["sigma"]), "normal"
    return np.exp(np.clip(Z @ np.asarray(fit["gamma"]), -5, 5)), "normal"


def p_at(mu: np.ndarray, sd: np.ndarray, line: np.ndarray, dist: np.ndarray) -> np.ndarray:
    return ev.p_above_line(mu, sd, line, dist)


def prob_for(
    kind: str, fit: dict[str, Any], mu_r: np.ndarray, d: pd.DataFrame, market: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(P(above line), point mean, sd) for one SD form. ``d`` needs L, early, neutral, dso, scale, dist."""
    mu_r = np.asarray(mu_r, float)
    if kind == "LA_line_hetero":
        p, point = predict_la(fit, mu_r, d, market)
        Z = cov(d["L"], d["early"], d["neutral"], d["dso"], market)
        sd = np.exp(np.clip(Z @ np.asarray(fit["theta"])[fit["kx"] :], -5, 5))
        return p, point, sd
    Z = cov(d["L"], d["early"], d["neutral"], d["dso"], market)
    sd, dist = sd_of(kind, fit, Z, d["scale"].to_numpy(float))
    dd = d["dist"].to_numpy() if dist == "served" else np.full(len(d), "normal")
    return p_at(mu_r, sd, d["L"], dd), mu_r, sd


def logloss(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return -(o * np.log(q) + (1 - o) * np.log(1 - q))


def calib_slope(p: np.ndarray, o: np.ndarray) -> dict[str, float]:
    """Logistic recalibration of o on logit(p): slope 1 / intercept 0 = calibrated; slope > 1 = under-confident."""
    from sklearn.linear_model import LogisticRegression

    q = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(q / (1 - q))[:, None]
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(x, o.astype(int))
    return {"slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def metrics(p: np.ndarray, o: np.ndarray) -> dict[str, Any]:
    ok = ~np.isnan(o) & ~np.isnan(p)
    p, o = p[ok], o[ok]
    return {
        "n": len(o),
        "logloss": float(logloss(p, o).mean()),
        "brier": float(((p - o) ** 2).mean()),
        "p_sd": float(p.std()),
        "p_mean_abs_from_half": float(np.abs(p - 0.5).mean()),
        "calibration": calib_slope(p, o),
    }


# ============================================================================================ fit (prior seasons)
_RULE: dict[str, Any] | None = None


def phase1_rule() -> dict[str, Any]:
    global _RULE
    if _RULE is None:
        rule, sha = ev.guard()
        if sha != fw.PHASE1_RULE_SHA:
            c.refuse("phase-1 rule sha changed")
        _RULE = rule
    return _RULE


def bc_correction(market: str, d: pd.DataFrame) -> np.ndarray:
    import challenger as ch

    art = json.loads(BC_ART[market].read_text(encoding="utf-8"))
    return ch.correction(art, d, phase1_rule())


def prior_frame(joined: pd.DataFrame, market: str, window: str) -> pd.DataFrame:
    import challenger as ch

    j = ch.rows_for(joined, phase1_rule(), market, window)
    tot = market == "total"
    mu = j["served_mu_total" if tot else "served_mu_margin"].to_numpy(float)
    L = j["line_total" if tot else "line_spread_home"].to_numpy(float)
    actual = mu + j["y_a_total" if tot else "y_a_spread"].to_numpy(float)
    corr = bc_correction(market, j)
    d = pd.DataFrame(
        {
            "date": j["game_date"].astype(str).to_numpy(),
            "mu_served": mu,
            "mu_r": mu + corr,
            "scale": j["served_scale_total" if tot else "served_scale_margin"].to_numpy(float),
            "dist": j["served_dist_total" if tot else "served_dist"].to_numpy(),
            "L": L,
            "actual": actual,
            "early": j["early28"].astype(float).to_numpy(),
            "neutral": j["neutral"].astype(float).to_numpy(),
            "dso": j["days_since_opener"].to_numpy(float),
        }
    )
    d = d[np.isfinite(d["actual"]) & np.isfinite(d["L"]) & np.isfinite(d["mu_r"])].reset_index(drop=True)
    a, Lv = d["actual"].to_numpy(float), d["L"].to_numpy(float)
    d["o"] = np.where(a > Lv, 1.0, np.where(a < Lv, 0.0, np.nan))
    return d


def _z(d: pd.DataFrame, market: str) -> np.ndarray:
    return cov(d["L"], d["early"], d["neutral"], d["dso"], market)


def served_p(d: pd.DataFrame) -> np.ndarray:
    return p_at(d["mu_served"].to_numpy(float), d["scale"].to_numpy(float), d["L"], d["dist"].to_numpy())


def fit_market(joined: pd.DataFrame, market: str) -> dict[str, Any]:
    tr, va, ho = (prior_frame(joined, market, w) for w in ("train", "validation", "holdout"))
    allp = pd.concat([tr, va, ho], ignore_index=True)
    fits = json.loads(fw.FITS_PATH.read_text(encoding="utf-8"))
    b = fits["members"][f"a:{market}:V10"]["beta"]
    v10 = fw.Beta(b["a"], b["b"], b["c"])
    out: dict[str, Any] = {
        "n": {"train": len(tr), "validation": len(va), "holdout": len(ho)},
        "mean_mae": {},
        "sd_specs": {},
        "reference": {},
    }
    for w, d in (("validation", va), ("holdout_PROVISIONAL", ho)):
        a = d["actual"].to_numpy(float)
        out["mean_mae"][w] = {
            "served": float(np.abs(a - d["mu_served"]).mean()),
            "research_mean": float(np.abs(a - d["mu_r"]).mean()),
        }
        o = d["o"].to_numpy(float)
        out["reference"][w] = {
            "served_p": metrics(served_p(d), o),
            "v10_beta_of_served_p": metrics(v10(served_p(d)), o),
        }
    for kind in SD_SPECS:
        if kind == "LA_line_hetero":
            fit = fit_la(tr, market)
        else:
            fit = (
                {}
                if kind == "SD0_served"
                else fit_sd(kind, (tr["actual"] - tr["mu_r"]).to_numpy(float), _z(tr, market))
            )
        rec: dict[str, Any] = {"train_fit": fit}
        for w, d in (("validation", va), ("holdout_PROVISIONAL", ho)):
            if kind == "LA_line_hetero":
                p, point = predict_la(fit, d["mu_r"].to_numpy(float), d, market)
                rec[w] = metrics(p, d["o"].to_numpy(float))
                rec[w]["mae_point"] = float(np.abs(d["actual"].to_numpy(float) - point).mean())
                continue
            sd, dist = sd_of(kind, fit, _z(d, market), d["scale"].to_numpy(float))
            dd = d["dist"].to_numpy() if dist == "served" else np.full(len(d), "normal")
            rec[w] = metrics(p_at(d["mu_r"].to_numpy(float), sd, d["L"], dd), d["o"].to_numpy(float))
        out["sd_specs"][kind] = rec
    chosen = min(SD_SPECS, key=lambda k: out["sd_specs"][k]["validation"]["logloss"])
    out["chosen_sd"] = chosen
    centred = min(CENTRED, key=lambda k: out["sd_specs"][k]["validation"]["logloss"])
    out["best_centred_sd"] = centred

    def refit(kind: str) -> dict[str, Any]:
        if kind == "SD0_served":
            return {}
        if kind == "LA_line_hetero":
            return fit_la(allp, market)
        return fit_sd(kind, (allp["actual"] - allp["mu_r"]).to_numpy(float), _z(allp, market))

    out["frozen_sd_fit"] = refit(chosen)
    out["frozen_centred_sd_fit"] = refit(centred)
    out["frozen_sd_fit_window"] = "every <= 2025-26 row (train + validation + holdout)"
    return out


# ============================================================================================ prior proxy rule grid
def rule_grid(market: str) -> list[dict[str, Any]]:
    bands = BAND_GRID if market == "moneyline" else ("all",)
    return [
        {"id": f"{market}|t{t:g}|{b}|cap{cap or 'none'}", "market": market, "t": t, "band": b, "cap": cap}
        for t in T_GRID
        for b in bands
        for cap in CAP_GRID
    ]


def apply_rule(
    rule: dict[str, Any],
    p_home: np.ndarray,
    ask_h: np.ndarray,
    ask_a: np.ndarray,
    day: np.ndarray,
    coef: float = c.FEE,
) -> dict[str, np.ndarray]:
    """Outcome-free. Side = the larger p_side - (ask + fee) of the two sides; a bet needs a FINITE ask on the chosen
    side (no-ask rows can never become graded bets). Daily cap keeps the top-N edges after fee per day."""
    p_home = np.asarray(p_home, float)
    ah, aa = np.asarray(ask_h, float), np.asarray(ask_a, float)
    eh = p_home - (ah + core.fee(ah, coef))
    ea = (1 - p_home) - (aa + core.fee(aa, coef))
    eh, ea = np.where(np.isfinite(eh), eh, -np.inf), np.where(np.isfinite(ea), ea, -np.inf)
    side = np.where(eh >= ea, 1.0, -1.0)
    after = np.maximum(eh, ea)
    ask = np.where(side > 0, ah, aa)
    p_side = np.where(side > 0, p_home, 1 - p_home)
    take = np.isfinite(after) & np.isfinite(ask) & np.isfinite(p_side) & (after >= rule["t"])
    if rule["band"] == "35_65":
        take &= (ask >= PRICE_BAND[0]) & (ask <= PRICE_BAND[1])
    if rule["cap"]:
        day = np.asarray(day)
        for dd in np.unique(day[take]):
            idx = np.where(take & (day == dd))[0]
            if len(idx) > rule["cap"]:
                drop = idx[np.argsort(-after[idx], kind="stable")][rule["cap"] :]
                take[drop] = False
    return {
        "side": np.where(take, side, 0.0),
        "ask": ask,
        "p_side": p_side,
        "edge": p_side - ask,
        "edge_after_fee": after,
    }


def side_won(side: np.ndarray, actual: np.ndarray, line: np.ndarray) -> np.ndarray:
    return fp.side_won(side, actual, line)


def daily_mean(day: np.ndarray, pnl: np.ndarray, bet: np.ndarray) -> tuple[float, int, int]:
    days = sorted(set(day[bet]))
    if not days:
        return float("nan"), 0, int(bet.sum())
    per = [float(pnl[bet & (day == d)].sum()) for d in days]
    return float(np.mean(per)), len(days), int(bet.sum())


def prior_grid(
    market: str, d: pd.DataFrame, p_home: np.ndarray, ask_h: np.ndarray, ask_a: np.ndarray
) -> dict:
    act, L, day = d["actual"].to_numpy(float), d["L"].to_numpy(float), d["date"].to_numpy()
    res = {}
    for r in rule_grid(market):
        s = apply_rule(r, p_home, ask_h, ask_a, day)
        won = side_won(s["side"], act, L)
        pnl = core.pnl_per_unit(won, np.where(s["side"] != 0, s["ask"], np.nan))
        bet = (s["side"] != 0) & ~np.isnan(won)
        m, nd, nb = daily_mean(day, pnl, bet)
        res[r["id"]] = {"mean_daily_u": m, "bet_days": nd, "bets": nb, "units": float(pnl[bet].sum())}
    ok = {k: v for k, v in res.items() if v["bets"] >= MIN_BETS["prior"] and np.isfinite(v["mean_daily_u"])}
    best = max(ok, key=lambda k: ok[k]["mean_daily_u"]) if ok else None
    pinned = best if best and ok[best]["mean_daily_u"] > 0 else None
    return {"grid": res, "best": best, "pinned": pinned, "abstain": pinned is None}


def ml_prior(
    joined: pd.DataFrame, window: str = "validation"
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Moneyline validation rows: M6 refit on TRAIN only (the frozen M6 used every <= 2025-26 row, so its
    validation probabilities would be in-sample), proxy asks = spread-implied fair + 1c each side."""
    import calib

    spec = {s.sid: s for s in calib.spec_list("moneyline")}["M6_line_hetero"]
    H = calib.history_frame(joined, "moneyline")
    tr, va = H[H["window"] == "train"], H[H["window"] == window].reset_index(drop=True)
    fit = calib.fit_spec(spec, tr)
    p, _ = calib.predict_spec(spec, fit, va)
    fair = calib.ml_fair(calib.ml_fair_fit(tr), va)
    d = pd.DataFrame({"date": va["date"].astype(str), "actual": va["actual"], "L": np.zeros(len(va))})
    return d, p, fair + ML_PROXY_PAD, (1 - fair) + ML_PROXY_PAD


def cmd_fit(_a: argparse.Namespace) -> int:
    _rule, joined = fw.phase1_joined()
    out: dict[str, Any] = {
        "outcome_window": "<= 2025-26 only (phase-1 library)",
        "markets": {},
        "prior_grid": {},
    }
    for m in ("spread", "total"):
        f = fit_market(joined, m)
        out["markets"][m] = f
        for w in ("validation", "holdout"):
            dw = prior_frame(joined, m, w)
            p, _, _ = prob_for(f["chosen_sd"], f["sd_specs"][f["chosen_sd"]]["train_fit"], dw["mu_r"], dw, m)
            px = np.full(len(dw), PROXY_ASK)
            g = prior_grid(m, dw, p, px, px)
            if w == "validation":
                out["prior_grid"][m] = g
                out["prior_grid"][m]["proxy"] = (
                    "validation rows, train-fit chosen SD form, 51c both sides at the ESPN close + fee"
                )
            else:
                out["prior_grid"][m]["holdout_PROVISIONAL"] = {
                    k: g["grid"][k] for k in {out["prior_grid"][m]["best"], f"{m}|t0|all|capnone"} if k
                }
    for w in ("validation", "holdout"):
        d, p, ah, aa = ml_prior(joined, w)
        g = prior_grid("moneyline", d, p, ah, aa)
        if w == "validation":
            out["prior_grid"]["moneyline"] = g
            out["prior_grid"]["moneyline"]["proxy"] = (
                "validation rows, M6 refit on train, spread-implied fair (train fit) + 1c each side + fee"
            )
        else:
            b = out["prior_grid"]["moneyline"]["best"]
            out["prior_grid"]["moneyline"]["holdout_PROVISIONAL"] = {
                k: g["grid"][k] for k in {b, "moneyline|t0|all|capnone"} if k
            }
    cal = json.loads(CAL_ARTS.read_text(encoding="utf-8"))
    out["moneyline"] = {
        "member": cal["markets"]["moneyline"]["family_member"],
        "evidence": "outputs/ncaab/ncaab_inv_calibration_261127.md (validation choice); fit on every <= 2025-26 row",
        "artifact_sha256": cal["artifact_sha256"],
    }
    c.write_json(FIT_PATH, out)
    for m in ("spread", "total"):
        f = out["markets"][m]
        print(
            m, "chosen", f["chosen_sd"], "centred", f["best_centred_sd"], "mae", f["mean_mae"]["validation"]
        )
        for k, v in f["sd_specs"].items():
            print(
                "  ",
                k,
                {x: round(v["validation"][x], 5) for x in ("logloss", "brier", "p_sd")},
                v["validation"]["calibration"],
            )
        print(
            "   ref",
            {k: round(v["logloss"], 5) for k, v in f["reference"]["validation"].items()},
            {k: round(v["p_sd"], 4) for k, v in f["reference"]["validation"].items()},
        )
    for m, g in out["prior_grid"].items():
        print(
            m,
            "best",
            g["best"],
            g["grid"].get(g["best"]) if g["best"] else None,
            "pinned",
            g["pinned"],
            "holdout",
            g.get("holdout_PROVISIONAL"),
        )
    return 0


# ============================================================================================ spec
def build_spec() -> dict[str, Any]:
    fit = c.read_json(FIT_PATH)
    cal = json.loads(CAL_ARTS.read_text(encoding="utf-8"))
    ens = json.loads(ENS_FITS.read_text(encoding="utf-8"))
    comps: dict[str, Any] = {}
    for m in ("spread", "total"):
        art = json.loads(BC_ART[m].read_text(encoding="utf-8"))
        f = fit["markets"][m]
        comps[m] = {
            "mean": f"served {c.SERVED_OF[m]} mean + bc ridge {art['groups']} (ridge intercept {art['ridge']['ymean']:.4f})",
            "bc_artifact": {"path": str(BC_ART[m].relative_to(c.REPO)).replace("\\", "/"),
                            "artifact_sha256": art["artifact_sha256"], "content_sha256": c.canonical_sha(art)},
            "sd": {"kind": f["chosen_sd"], "fit": f["frozen_sd_fit"], "window": f["frozen_sd_fit_window"]},
            "sd_unshrunk": {"kind": f["best_centred_sd"], "fit": f["frozen_centred_sd_fit"],
                            "role": "SENSITIVITY only: the best SD centred on the research mean (no line anchoring); "
                            "worse than a coin flip on validation log-loss"},
            "validation_evidence": {"mean_mae": f["mean_mae"], "sd_specs": {k: v["validation"] for k, v in f["sd_specs"].items()},
                                    "reference": f["reference"]["validation"]},
        }  # fmt: skip
    comps["moneyline"] = {
        "member": "M6_line_hetero",
        "fit": cal["markets"]["moneyline"]["fits"]["M6_line_hetero"]["fit_all_le_2025_26"],
        "calibrators_artifact_sha256": cal["artifact_sha256"],
        "line": "point-in-time ncaab-spread-v7 home line (latest pre-tip row created <= decision time)",
    }
    rules = {}
    for m in ("spread", "moneyline"):
        g = fit["prior_grid"][m]
        rules[m] = {"chosen_on": "prior-season proxy grid (no 2026-27 development day for this market)",
                    "pinned": g["pinned"], "abstain": g["abstain"], "best": g["best"]}  # fmt: skip
    rules["total"] = {
        "chosen_on": f"2026-27 development days <= {c.DEV_LAST} (real two-sided asks), pinned in rule_pin_261127.json",
        "prior_proxy_best": fit["prior_grid"]["total"]["best"],
    }
    return {
        "id": c.MODEL_ID,
        "date": "2026-11-28",
        "quick_task": "261127-ncaab-focus",
        "not_served": "research only: not in production.yaml, nothing wired into src/, config, calibrators, ledger "
        "or buyer state",
        "outcome_window_for_every_fit": "<= 2025-26",
        "phase1_rule_sha256": fw.PHASE1_RULE_SHA,
        "components": comps,
        "early_season": f"early = days since the season opener < {EARLY_DAYS} (2026-27 opener {OPENER_2027}); "
        "carried by the SD covariates and by M6",
        "excluded": EXCLUDED,
        "shadow_only_candidates": {
            "a1_shift_total": "served v6 - 1.79 (ridge intercept only)",
            "v10_beta": "phase-1 V10 beta on served p (descriptive; the over-shrink defect)",
            "m6_moneyline": "= the research moneyline",
            "pm_centre_k": {
                "market_fair": "midpoint of the home/over ask and 1 - away/under ask",
                "dist": {m: ens["markets"][m]["L"]["dist"] for m in ("spread", "total")},
                "k": {m: ens["markets"][m]["L0_const"] for m in ("spread", "total")},
            },
            "control": "served probability under the same bet rule",
        },
        "bet_rule": {
            "form": "bet the side with the larger p_side - ask - fee when >= t; finite two-sided ask (moneyline: the "
            "served side's ask); one bet per game and market (earliest first-sighting decision point)",
            "fee": "0.07 x p x (1 - p) taker; rebated 0.0695 x 30% sensitivity",
            "quote_filters": {"max_age_min": c.QUOTE_MAX_AGE_MIN, "max_overround": c.WIDE_MAX_OVERROUND},
            "grid": {m: [r["id"] for r in rule_grid(m)] for m in c.MARKETS},
            "K_rule": sum(len(rule_grid(m)) for m in c.MARKETS),
            "selection": "best mean daily flat PnL with min bets (prior 100, dev 15); abstain if <= 0",
            "fixed_like_for_like": "t = 0, all prices, no cap: the primary side-by-side rule",
            "pinned_by_market": rules,
            "sizing": "1U flat and the edge-scaled ledger chain + buyer caps (daily_261127/core.py)",
        },
    }


def spec_sha() -> str:
    return c.json_sha(SPEC_PATH)


def cmd_pin(_a: argparse.Namespace) -> int:
    spec = build_spec()
    c.write_json(SPEC_PATH, spec)
    sha = spec_sha()
    SPEC_STAMP.write_text(f"{sha}  model_spec_261127.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    sha = spec_sha()
    ok = sha == SPEC_STAMP.read_text(encoding="utf-8").split()[0]
    print("OK" if ok else "MISMATCH", sha)
    return 0 if ok else 1


_SPEC: dict[str, Any] | None = None


def load_spec(check: bool = True) -> dict[str, Any]:
    global _SPEC
    if _SPEC is None:
        if check and spec_sha() != SPEC_STAMP.read_text(encoding="utf-8").split()[0]:
            c.refuse("model spec differs from its sha256 stamp")
        _SPEC = c.read_json(SPEC_PATH)
    return _SPEC


# ============================================================================================ predict
def dso_of(day: str) -> float:
    return float((date.fromisoformat(day) - date.fromisoformat(OPENER_2027)).days)


def model_columns() -> list[str]:
    """Every phase-1 library column the bc ridges read."""
    import challenger as ch

    cols: list[str] = []
    for m in ("spread", "total"):
        art = json.loads(BC_ART[m].read_text(encoding="utf-8"))
        cols += ch.group_cols(phase1_rule(), tuple(art["groups"]), m)
    return sorted(set(cols))


def phase1_layout(d: pd.DataFrame, market: str) -> pd.DataFrame:
    """The phase-1 design column names for the served mean and the decision line (forward_pnl.load_frame)."""
    d = d.copy()
    sp = market == "spread"
    nan = np.full(len(d), np.nan)
    d["served_mu_margin"] = d["mu"].to_numpy(float) if sp else nan
    d["served_scale_margin"] = d["scale"].to_numpy(float) if sp else nan
    d["served_dist"] = "t8" if sp else None
    d["line_spread_home"] = d["line_home"].to_numpy(float) if sp else nan
    d["served_mu_total"] = nan if sp else d["mu"].to_numpy(float)
    d["served_scale_total"] = nan if sp else d["scale"].to_numpy(float)
    d["served_dist_total"] = None if sp else "normal"
    d["line_total"] = nan if sp else d["line_home"].to_numpy(float)
    return d


def predict_frame(d: pd.DataFrame, spec: dict[str, Any] | None = None) -> pd.DataFrame:
    """Vectorised core: one row per (game, market) decision point. Outcome-free.

    Needs per row: market_type, game_day, line_home, mu, scale, dist, neutral; spread/total also the phase-1
    feature columns + ``rated``; moneyline also ``L`` (PIT spread line) and ``p_served`` (home win). Returns
    mu_r / sd_r / p_r (P(home cover / over / home win) at the row's line) and no_call_r (None = called)."""
    spec = spec or load_spec()
    out = pd.DataFrame(index=d.index)
    for col in ("mu_r", "mu_r_point", "sd_r", "p_r", "p_r_unshrunk"):
        out[col] = np.nan
    out["no_call_r"] = None
    for m in ("spread", "total"):
        mm = (d["market_type"] == m).to_numpy()
        if not mm.any():
            continue
        sub = d.loc[mm]
        comp = spec["components"][m]
        rated = (
            sub["rated"].astype("boolean").fillna(False).astype(bool).to_numpy()
            if "rated" in sub
            else np.zeros(len(sub), bool)
        )
        corr = (
            bc_correction(m, phase1_layout(sub.reset_index(drop=True), m))
            if rated.any()
            else np.full(len(sub), np.nan)
        )
        mu = sub["mu"].to_numpy(float) + corr
        dso = sub["game_day"].map(dso_of).to_numpy(float)
        g = pd.DataFrame({"L": sub["line_home"].to_numpy(float), "early": (dso < EARLY_DAYS).astype(float),
                          "neutral": sub["neutral"].astype(float).to_numpy(), "dso": dso,
                          "scale": sub["scale"].to_numpy(float), "dist": sub["dist"].to_numpy()})  # fmt: skip
        ok = np.isfinite(mu) & np.isfinite(g["L"].to_numpy())
        p, point, sd = (np.full(len(sub), np.nan) for _ in range(3))
        pu = np.full(len(sub), np.nan)
        if ok.any():
            gk = g[ok].reset_index(drop=True)
            p[ok], point[ok], sd[ok] = prob_for(comp["sd"]["kind"], comp["sd"]["fit"], mu[ok], gk, m)
            pu[ok], _, _ = prob_for(comp["sd_unshrunk"]["kind"], comp["sd_unshrunk"]["fit"], mu[ok], gk, m)
        nc = np.where(~rated, "NO_CALL_UNRATED_FEATURES", np.where(~ok, "NO_CALL_MISSING_INPUT", None))
        called = pd.isna(nc)
        out.loc[mm, "mu_r"] = np.where(called, mu, np.nan)
        out.loc[mm, "mu_r_point"] = np.where(called, point, np.nan)
        out.loc[mm, "sd_r"] = np.where(called, sd, np.nan)
        out.loc[mm, "p_r"] = np.where(called, p, np.nan)
        out.loc[mm, "p_r_unshrunk"] = np.where(called, pu, np.nan)
        out.loc[mm, "no_call_r"] = nc
    mm = (d["market_type"] == "moneyline").to_numpy()
    if mm.any():
        import calib

        sub = d.loc[mm].reset_index(drop=True)
        cal = {
            "markets": {
                "moneyline": {
                    "fits": {"M6_line_hetero": {"fit_all_le_2025_26": spec["components"]["moneyline"]["fit"]}}
                }
            }
        }
        dso = sub["game_day"].map(dso_of).to_numpy(float)
        h = pd.DataFrame({"mu": sub["mu"].astype(float), "L": sub["L"].astype(float), "p_served": sub["p_served"].astype(float),
                          "early": (dso < EARLY_DAYS).astype(float), "neutral": sub["neutral"].astype(float), "dso": dso})  # fmt: skip
        ok = h["L"].notna() & h["mu"].notna()
        p = np.full(len(h), np.nan)
        pt = np.full(len(h), np.nan)
        if ok.any():
            pp, point = calib._calib_probs("moneyline", h[ok].reset_index(drop=True), cal, "M6_line_hetero")
            p[ok.to_numpy()], pt[ok.to_numpy()] = pp, point
        nc = np.where(
            h["L"].isna(),
            "NO_CALL_NO_PIT_SPREAD_LINE",
            np.where(h["mu"].isna(), "NO_CALL_MISSING_INPUT", None),
        )
        out.loc[mm, "p_r"] = p
        out.loc[mm, "p_r_unshrunk"] = p
        out.loc[mm, "mu_r"] = pt
        out.loc[mm, "mu_r_point"] = pt
        out.loc[mm, "no_call_r"] = nc
    return out


def pit_check(game_row: dict[str, Any], decision_time: datetime) -> str | None:
    """Fail-closed point-in-time checks for one decision point; None = every input predates ``decision_time``."""
    t = decision_time
    if fw.parse_utc(game_row["created_at_utc"]) > t:
        return "NO_CALL_ROW_AFTER_DECISION"
    if fw.parse_utc(game_row["event_start_utc"]) <= t:
        return "NO_CALL_GAME_STARTED"
    cut = game_row.get("history_cut_day")
    if (
        game_row["market_type"] != "moneyline"
        and isinstance(cut, str)
        and cut > t.astimezone(c.EASTERN).date().isoformat()
    ):
        return "NO_CALL_FEATURES_AFTER_DECISION"
    q = game_row.get("quote_observed_utc")
    if isinstance(q, str) and q and fw.parse_utc(q) > t:
        return "NO_CALL_QUOTE_AFTER_DECISION"
    return None


def predict(
    game_row: dict[str, Any], decision_time: datetime, spec: dict[str, Any] | None = None
) -> dict[str, Any]:
    """predict(game_row, decision_time) -> {market: {mean, line_anchored_point, sd, prob, no_call}} for ONE point.

    ``mean`` is the structural research mean (served + bc ridge; M6 point for moneyline); ``prob`` comes from the chosen
    SD form, which for spread / total is line-anchored: N(line_anchored_point, sd).

    Point-in-time and fail-closed (``pit_check``): a row created after ``decision_time``, a game that has started,
    features cut after the decision day or a quote observed after ``decision_time`` is a NO_CALL."""
    m = game_row["market_type"]
    nc = pit_check(game_row, decision_time)
    if nc:
        return {m: {"mean": None, "sd": None, "prob": None, "no_call": nc}}
    r = predict_frame(pd.DataFrame([game_row]), spec).iloc[0]
    return {m: {"mean": None if pd.isna(r["mu_r"]) else float(r["mu_r"]),
                "line_anchored_point": None if pd.isna(r["mu_r_point"]) else float(r["mu_r_point"]),
                "sd": None if pd.isna(r["sd_r"]) else float(r["sd_r"]),
                "prob": None if pd.isna(r["p_r"]) else float(r["p_r"]),
                "prob_meaning": {"spread": "P(home covers line_home)", "total": "P(over line_home)",
                                 "moneyline": "P(home wins)"}[m],
                "no_call": r["no_call_r"]}}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "pin", "verify-pin"):
        sub.add_parser(name)
    a = p.parse_args(argv)
    return {"fit": cmd_fit, "pin": cmd_pin, "verify-pin": cmd_verify_pin}[a.cmd](a)


if __name__ == "__main__":
    _ = datetime, sys
    raise SystemExit(main())
