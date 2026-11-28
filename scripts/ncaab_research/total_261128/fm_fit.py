"""Build (fit, select, freeze, pin) ncaab-atlas on PRIOR SEASONS ONLY (<= 2025-26). No 2026-27 outcome is read.

    python fm_fit.py discover     # 60/20/20 selection + walk-forward accuracy diagnostics -> build JSON
    python fm_fit.py pin          # spec_full_261128.json + LF content-sha stamp (commit before any 2026-27 use)
    python fm_fit.py verify-pin

Selection protocol (fixed in code before any table was produced):
    1. Engine per market (K_engine = 3): the engine column whose ``dev`` component has the lowest VALIDATION log-loss.
    2. Forward stepwise over ``fm_model.TERMS`` in the listed order: a term is kept only if adding it improves
       VALIDATION binary log-loss at the line with a date-clustered 95% lower bound above 0 (``dev`` against the
       line-only model C0). Every candidate is fitted on TRAIN only.
    3. Optional served input: ``served_gap`` (served mean - line) is tested walk-forward by season (fit on seasons
       < s, evaluate s). It is used only if the pooled gain's 95% lower bound is above 0 AND every season gains.
    4. Moneyline: the spread location vs the line-only location (gate as 2); engine-only fallback fitted for rows
       without a spread line.
    5. Freeze: the chosen spec refitted on every <= 2025-26 row.
"""

from __future__ import annotations

import argparse
from typing import Any

import fm_common as c
import fm_model as fmm
import fm_prior as fpr
import numpy as np
import pandas as pd

BUILD = c.OUT / "build_diagnostics.json"
TRIM_MADS = 6.0


# ============================================================================================ fitting primitives
def fit_point(X: np.ndarray, r: np.ndarray) -> tuple[float, list[float]]:
    """Median (LAD) regression of r = actual - line on X (intercept q0), by deterministic IRLS (the LP solver took
    ~30 s per fit on 24k rows; IRLS reaches the same median fit to ~1e-3 points in milliseconds)."""
    if X.shape[1] == 0:
        return float(np.median(r)), []
    A = np.column_stack([np.ones(len(r)), X])
    th = np.linalg.lstsq(A, r, rcond=None)[0]
    for _ in range(200):
        w = 1.0 / np.maximum(np.abs(r - A @ th), 1e-3)
        new = np.linalg.lstsq(A * np.sqrt(w)[:, None], r * np.sqrt(w), rcond=None)[0]
        if np.max(np.abs(new - th)) < 1e-7:
            th = new
            break
        th = new
    return float(th[0]), [float(b) for b in th[1:]]


def fit_sd(resid: np.ndarray, Z: np.ndarray) -> list[float]:
    from scipy import optimize

    med = np.median(resid)
    keep = np.abs(resid - med) <= TRIM_MADS * 1.4826 * np.median(np.abs(resid - med))
    r, Zk = resid[keep], Z[keep]
    g0 = np.zeros(Z.shape[1])
    g0[0] = np.log(r.std())

    def nll(g: np.ndarray) -> float:
        ls = np.clip(Zk @ g, -5, 5)
        return float((ls + 0.5 * (r / np.exp(ls)) ** 2).sum())

    return [float(x) for x in optimize.minimize(nll, g0, method="L-BFGS-B").x]


def fit_prob(
    X: np.ndarray, s: np.ndarray, o: np.ndarray, offset: np.ndarray | None = None
) -> tuple[float, list[float]]:
    """Probit location on the binary outcome: P = Phi((offset + a + X b) / s), fixed heteroscedastic s."""
    from scipy import optimize

    ok = ~np.isnan(o)
    Xk, sk, ok_o = X[ok], s[ok], o[ok]
    off = np.zeros(int(ok.sum())) if offset is None else offset[ok]

    def f(th: np.ndarray) -> float:
        z = (off + th[0] + (Xk @ th[1:] if Xk.shape[1] else 0.0)) / sk
        return float(c.logloss(c.ncdf(z), ok_o).sum())

    th = optimize.minimize(f, np.zeros(1 + X.shape[1]), method="L-BFGS-B").x
    return float(th[0]), [float(b) for b in th[1:]]


def fit_component(tr: pd.DataFrame, market: str, terms: list[str]) -> dict[str, Any]:
    X = fmm.term_matrix(market, tr, terms)
    L, a = tr["L"].to_numpy(float), tr["actual"].to_numpy(float)
    q0, beta = fit_point(X, a - L)
    point = L + q0 + (X @ np.asarray(beta) if terms else 0.0)
    g = fit_sd(a - point, fmm.sd_matrix(market, tr))
    s = np.exp(np.clip(fmm.sd_matrix(market, tr) @ np.asarray(g), -5, 5))
    pa, pb = fit_prob(X, s, tr["o"].to_numpy(float))
    return {"terms": list(terms), "point_q0": q0, "point_beta": beta, "sd_gamma": g, "prob_a": pa, "prob_b": pb,
            "n_fit": len(tr)}  # fmt: skip


def evaluate(fit: dict[str, Any], d: pd.DataFrame, market: str) -> dict[str, np.ndarray]:
    mu_p, point, s = fmm.location(fit, market, d)
    return {"p": fmm.p_above(mu_p, s, d["L"].to_numpy(float)), "point": point, "sd": s, "mu_p": mu_p}


# ============================================================================================ metrics
def calib_slope(p: np.ndarray, o: np.ndarray) -> dict[str, float]:
    from sklearn.linear_model import LogisticRegression

    q = np.clip(p, 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.log(q / (1 - q))[:, None], o.astype(int))
    return {"slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def metrics(
    p: np.ndarray, o: np.ndarray, point: np.ndarray | None = None, actual: np.ndarray | None = None
) -> dict:
    ok = ~np.isnan(o) & np.isfinite(p)
    pk, ok_o = p[ok], o[ok]
    out: dict[str, Any] = {"n_prob": int(ok.sum()), "logloss": float(c.logloss(pk, ok_o).mean()),
                           "brier": float(((pk - ok_o) ** 2).mean()), "calibration": calib_slope(pk, ok_o),
                           "p_quantiles_1_5_50_95_99": [float(np.quantile(pk, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)],
                           "share_p_above_half": float((pk > 0.5).mean()), "observed_rate": float(ok_o.mean())}  # fmt: skip
    bins = np.clip((pk * 10).astype(int), 0, 9)
    out["bins"] = [{"bin": f"{b * 10}-{b * 10 + 10}%", "n": int((bins == b).sum()), "mean_p": float(pk[bins == b].mean()),
                    "observed": float(ok_o[bins == b].mean())} for b in range(10) if (bins == b).sum() >= 30]  # fmt: skip
    if point is not None and actual is not None:
        e = actual - point
        out.update(
            mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())), bias=float(e.mean()), n=len(e)
        )
    return out


def sd_calibration(actual: np.ndarray, centre: np.ndarray, sd: np.ndarray) -> dict[str, Any]:
    """z = (actual - centre) / sd: a calibrated SD gives z sd ~1, ~68% within 1 sd and ~95% within 2 sd."""
    z = (np.asarray(actual, float) - np.asarray(centre, float)) / np.asarray(sd, float)
    z = z[np.isfinite(z)]
    return {"z_mean": float(z.mean()), "z_sd": float(z.std()), "within_1sd": float((np.abs(z) < 1).mean()),
            "within_2sd": float((np.abs(z) < 2).mean()), "mean_sd": float(np.nanmean(sd))}  # fmt: skip


def winner_correct(actual_margin: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Share of non-tied games whose winner the prediction got right (pred = expected home margin or P - 0.5)."""
    a, q = np.asarray(actual_margin, float), np.asarray(pred, float)
    ok = (a != 0) & np.isfinite(a) & np.isfinite(q) & (q != 0)
    return {"n": int(ok.sum()), "pct": float(100 * ((a[ok] > 0) == (q[ok] > 0)).mean())}


def gate(base_p: np.ndarray, cand_p: np.ndarray, o: np.ndarray, days: np.ndarray) -> dict[str, Any]:
    ok = ~np.isnan(o)
    g = c.boot_day(days[ok], c.logloss(base_p[ok], o[ok]) - c.logloss(cand_p[ok], o[ok]))
    g["pass"] = bool(g.get("n") and g["ci95"][0] > 0)
    return g


# ============================================================================================ selection
def select_market(prior: pd.DataFrame, market: str) -> dict[str, Any]:
    eng_kind = "total" if market == "total" else "margin"
    out: dict[str, Any] = {"engines": {}, "steps": []}
    best = None
    for col in fpr.ENGINES[eng_kind]:
        f = fpr.market_frame(prior, market, col)
        tr, va = f[f["window"] == "train"], f[f["window"] == "validation"]
        fit = fit_component(tr, market, ["dev"])
        ev = evaluate(fit, va, market)
        m = metrics(ev["p"], va["o"].to_numpy(float), ev["point"], va["actual"].to_numpy(float))
        e_mae = float(np.abs(va["actual"] - va["E"]).mean())
        out["engines"][col] = {"validation_logloss_dev": m["logloss"], "validation_mae_dev": m["mae"],
                               "validation_engine_only_raw_mae": e_mae}  # fmt: skip
        if best is None or m["logloss"] < out["engines"][best]["validation_logloss_dev"]:
            best = col
    out["engine"] = best
    f = fpr.market_frame(prior, market, best)
    tr, va = (
        f[f["window"] == "train"].reset_index(drop=True),
        f[f["window"] == "validation"].reset_index(drop=True),
    )
    o, days = va["o"].to_numpy(float), va["date"].to_numpy()
    accepted: list[str] = []
    cur = evaluate(fit_component(tr, market, accepted), va, market)
    out["C0_line_only_validation"] = metrics(cur["p"], o, cur["point"], va["actual"].to_numpy(float))
    for t in fmm.TERMS[market]:
        cand_terms = [*accepted, t]
        ev = evaluate(fit_component(tr, market, cand_terms), va, market)
        g = gate(cur["p"], ev["p"], o, days)
        d_mae = c.boot_day(days, np.abs(va["actual"] - cur["point"]) - np.abs(va["actual"] - ev["point"]))
        out["steps"].append({"term": t, "tested_with": list(accepted), "logloss_gain": g, "mae_gain": d_mae,
                             "accepted": g["pass"]})  # fmt: skip
        if g["pass"]:
            accepted, cur = cand_terms, ev
    out["terms"] = accepted
    out["K_terms"] = len(fmm.TERMS[market])
    return out


def served_gap_test(prior: pd.DataFrame, market: str, engine: str, terms: list[str]) -> dict[str, Any]:
    f = fpr.market_frame(prior, market, engine)
    f = f[np.isfinite(f["served_mu"])].reset_index(drop=True)
    seasons = sorted(f["season"].unique())
    res: dict[str, Any] = {
        "rule": "pooled walk-forward log-loss gain 95% LB > 0 AND every season gains",
        "seasons": {},
    }
    pool_d, pool_x = [], []
    for s in seasons[1:]:
        tr, te = f[f["season"] < s], f[f["season"] == s].reset_index(drop=True)
        a = evaluate(fit_component(tr, market, terms), te, market)
        b = evaluate(fit_component(tr, market, [*terms, fmm.OPTIONAL_SERVED]), te, market)
        o = te["o"].to_numpy(float)
        ok = ~np.isnan(o)
        x = c.logloss(a["p"][ok], o[ok]) - c.logloss(b["p"][ok], o[ok])
        mae = np.abs(te["actual"] - a["point"]) - np.abs(te["actual"] - b["point"])
        res["seasons"][str(s)] = {
            "n": int(ok.sum()),
            "logloss_gain": float(x.mean()),
            "mae_gain": float(mae.mean()),
        }
        pool_d.append(te["date"].to_numpy()[ok])
        pool_x.append(x)
    if pool_x:
        g = c.boot_day(np.concatenate(pool_d), np.concatenate(pool_x))
        res["pooled_logloss_gain"] = g
        res["adopted"] = bool(
            g["ci95"][0] > 0 and all(v["logloss_gain"] > 0 for v in res["seasons"].values())
        )
    else:
        res["adopted"] = False
    return res


def walk_forward(prior: pd.DataFrame, market: str, engine: str, terms: list[str]) -> dict[str, Any]:
    """Per-season stability of the chosen spec vs line-only (fit on seasons < s): diagnostics, not a gate."""
    f = fpr.market_frame(prior, market, engine)
    out = {}
    for s in sorted(f["season"].unique())[2:]:
        tr, te = f[f["season"] < s], f[f["season"] == s].reset_index(drop=True)
        a = evaluate(fit_component(tr, market, []), te, market)
        b = evaluate(fit_component(tr, market, terms), te, market)
        o = te["o"].to_numpy(float)
        ok = ~np.isnan(o)
        out[str(s)] = {"n": int(ok.sum()),
                       "logloss_line_only": float(c.logloss(a["p"][ok], o[ok]).mean()),
                       "logloss_model": float(c.logloss(b["p"][ok], o[ok]).mean()),
                       "mae_line": float(np.abs(te["actual"] - te["L"]).mean()),
                       "mae_model_point": float(np.abs(te["actual"] - b["point"]).mean()),
                       "p_sd": float(np.std(b["p"]))}  # fmt: skip
    return out


def ml_location_fit(sfit: dict[str, Any], use: bool, line_only: dict[str, Any]) -> dict[str, Any]:
    """The spread-component fit whose location feeds the moneyline: the chosen spread fit, or the line itself
    (location = L, the line-only SD shape) when the spread location did not pass its gate."""
    if use:
        return sfit
    return {
        "terms": [],
        "point_q0": 0.0,
        "point_beta": [],
        "sd_gamma": line_only["sd_gamma"],
        "prob_a": 0.0,
        "prob_b": [],
    }


def fit_ml(d: pd.DataFrame, loc: dict[str, Any]) -> dict[str, float]:
    """P(home win) = Phi((a + mu_p) / (kappa s)) on the binary win outcome (``o_win``)."""
    from scipy import optimize

    mu_p, _pt, s = fmm.location(loc, "spread", d)
    o = d["o_win"].to_numpy(float)
    ok = ~np.isnan(o)

    def nll(th: np.ndarray) -> float:
        return float(c.logloss(c.ncdf((th[0] + mu_p[ok]) / (np.exp(th[1]) * s[ok])), o[ok]).sum())

    th = optimize.minimize(nll, np.zeros(2), method="L-BFGS-B").x
    return {"a": float(th[0]), "kappa": float(np.exp(th[1]))}


def p_ml(d: pd.DataFrame, loc: dict[str, Any], ml: dict[str, float]) -> np.ndarray:
    mu_p, _pt, s = fmm.location(loc, "spread", d)
    return c.ncdf((ml["a"] + mu_p) / (ml["kappa"] * s))


def win_frame(prior: pd.DataFrame, engine: str) -> pd.DataFrame:
    f = fpr.market_frame(prior, "spread", engine)
    return f.assign(o_win=np.where(f["actual"] > 0, 1.0, np.where(f["actual"] < 0, 0.0, np.nan)))


def ml_fits(prior: pd.DataFrame, engine: str, spread_fit_tr: dict[str, Any], spread_terms: list[str]) -> dict:
    """Moneyline on the spread rows (o = home win): line-only location vs spread location; engine-only fallback."""
    f = win_frame(prior, engine)
    tr, va, ho = (f[f["window"] == w].reset_index(drop=True) for w in ("train", "validation", "holdout"))
    lo_tr = fit_component(tr, "spread", [])
    loc0, loc1 = ml_location_fit(spread_fit_tr, False, lo_tr), ml_location_fit(spread_fit_tr, True, lo_tr)
    m0, m1 = fit_ml(tr, loc0), fit_ml(tr, loc1)
    p0, p1 = p_ml(va, loc0, m0), p_ml(va, loc1, m1)
    g = gate(p0, p1, va["o_win"].to_numpy(float), va["date"].to_numpy())
    eo = engine_only_fit(tr)
    use = bool(g["pass"]) and bool(spread_terms)
    loc, mm = (loc1, m1) if use else (loc0, m0)
    return {"ML0_line_only_validation": metrics(p0, va["o_win"].to_numpy(float)),
            "ML1_spread_location_validation": metrics(p1, va["o_win"].to_numpy(float)),
            "gate_ML1_vs_ML0": g, "use_spread_location": use,
            "chosen_validation": metrics(p_ml(va, loc, mm), va["o_win"].to_numpy(float)),
            "chosen_holdout_PROVISIONAL": metrics(p_ml(ho, loc, mm), ho["o_win"].to_numpy(float)),
            "engine_only_validation": metrics(engine_only_p(eo, va), va["o_win"].to_numpy(float)),
            "engine_only_holdout_PROVISIONAL": metrics(engine_only_p(eo, ho), ho["o_win"].to_numpy(float)),
            "train_fit": {"location": loc, **mm}}  # fmt: skip


def engine_only_fit(tr: pd.DataFrame) -> dict[str, Any]:
    E, a = tr["E"].to_numpy(float), tr["actual"].to_numpy(float)
    q0, (q1,) = fit_point(E[:, None], a)
    mean = q0 + q1 * E
    g = fit_sd(a - mean, fmm.sd_matrix("spread", tr.assign(L=E)))
    s = np.exp(np.clip(fmm.sd_matrix("spread", tr.assign(L=E)) @ np.asarray(g), -5, 5))
    win = np.where(a > 0, 1.0, np.where(a < 0, 0.0, np.nan))
    pa, _ = fit_prob(np.zeros((len(tr), 0)), s, win, offset=mean)
    return {"q0": q0, "q1": float(q1), "sd_gamma": g, "a": pa}


def engine_only_p(fit: dict[str, Any], d: pd.DataFrame) -> np.ndarray:
    mean, s = fmm.engine_only(fit, d)
    return c.ncdf((fit["a"] + mean) / s)


# ============================================================================================ discover / freeze
def cmd_discover(_a: argparse.Namespace) -> int:
    prior = fpr.prior_frame()
    build: dict[str, Any] = {"model_id": c.MODEL_ID, "outcome_window": "<= 2025-26 only (phase-1 library, guarded join)",
                             "split": "phase-1 chronological 60/20/20: train < 2023-12-18, validation .. 2025-02-08, "
                                      "holdout .. 2026-04-06 (holdout PROVISIONAL: read by phase 1)",
                             "markets": {}}  # fmt: skip
    frozen: dict[str, Any] = {}
    tr_fits: dict[str, Any] = {}
    for m in ("total", "spread"):
        sel = select_market(prior, m)
        served = served_gap_test(prior, m, sel["engine"], sel["terms"])
        terms = [*sel["terms"], fmm.OPTIONAL_SERVED] if served["adopted"] else sel["terms"]
        f = fpr.market_frame(prior, m, sel["engine"])
        tr, va, ho = (f[f["window"] == w].reset_index(drop=True) for w in ("train", "validation", "holdout"))
        fit_tr = fit_component(tr, m, terms)
        tr_fits[m] = fit_tr
        diag = {}
        for w, d in (("validation", va), ("holdout_PROVISIONAL", ho)):
            ev = evaluate(fit_tr, d, m)
            l0 = evaluate(fit_component(tr, m, []), d, m)
            o, a = d["o"].to_numpy(float), d["actual"].to_numpy(float)
            diag[w] = {"model": metrics(ev["p"], o, ev["point"], a), "no_terms_C0": metrics(l0["p"], o, l0["point"], a),
                       "sd_calibration": sd_calibration(a, ev["mu_p"], ev["sd"]),
                       "engine_only_input_mae": float(np.abs(a - d["E"]).mean()),
                       "line_input_mae": float(np.abs(a - d["L"]).mean()),
                       "logloss_gain_vs_C0": gate(l0["p"], ev["p"], o, d["date"].to_numpy())}  # fmt: skip
            if m == "spread":
                diag[w]["winner_correct_point"] = winner_correct(a, ev["point"])
                diag[w]["winner_correct_engine_only"] = winner_correct(a, d["E"].to_numpy(float))
            if m == "total":
                diag[w]["early_vs_rest"] = {k: metrics(ev["p"][msk], o[msk], ev["point"][msk], a[msk])
                                            for k, msk in (("early", d["n_min"].to_numpy() < c.EARLY_GAMES),
                                                           ("rest", d["n_min"].to_numpy() >= c.EARLY_GAMES))}  # fmt: skip
        build["markets"][m] = {"selection": sel, "served_gap_test": served, "terms_final": terms, "diagnostics": diag,
                               "walk_forward_by_season": walk_forward(prior, m, sel["engine"], terms),
                               "train_fit": fit_tr}  # fmt: skip
        frozen[m] = {**fit_component(f, m, terms), "engine": sel["engine"]}
        print(m, "engine", sel["engine"], "terms", terms, "served adopted", served["adopted"], flush=True)
    # moneyline
    eng = build["markets"]["spread"]["selection"]["engine"]
    ml = ml_fits(prior, eng, tr_fits["spread"], build["markets"]["spread"]["terms_final"])
    f = win_frame(prior, eng)
    tr, va, ho = (f[f["window"] == w].reset_index(drop=True) for w in ("train", "validation", "holdout"))
    use = ml["use_spread_location"]
    loc_tr, mlt = ml["train_fit"]["location"], {k: ml["train_fit"][k] for k in ("a", "kappa")}
    for w, d in (("validation", va), ("holdout_PROVISIONAL", ho)):
        pw = p_ml(d, loc_tr, mlt)
        ml[f"winner_correct_{w}"] = winner_correct(d["actual"].to_numpy(float), pw - 0.5)
        ml[f"winner_correct_engine_only_{w}"] = winner_correct(
            d["actual"].to_numpy(float), engine_only_p(engine_only_fit(tr), d) - 0.5
        )
    build["markets"]["moneyline"] = ml
    loc_full = ml_location_fit(frozen["spread"], use, fit_component(f, "spread", []))
    frozen["moneyline"] = {**fit_ml(f, loc_full), "use_spread_location": use, "location_fit": loc_full,
                           "engine_only": engine_only_fit(f)}  # fmt: skip
    build["frozen"] = frozen
    c.write_json(BUILD, build)
    print("moneyline use_spread_location", use, "build ->", BUILD)
    return 0


def engine_spec(name: str) -> dict[str, Any]:
    """Parse an engine cache column name into the engine's constructor arguments (inv_ratings_261127 naming)."""
    kind, body = name.split("_", 1)
    parts = body.split("_")
    if parts[0] == "rg":
        lam, rho, hl, cap = (float(parts[i][1:]) for i in range(1, 5))
        return {
            "engine": "ridge_margin_chain",
            "lam0": lam,
            "rho": rho,
            "half_life": hl or None,
            "cap": cap or None,
        }
    if parts[0] == "kf":
        return {"engine": "kalman_margin_chain", "p0": float(parts[1][1:]), "q": float(parts[2][1:])}
    lam, rho, hl = (float(parts[i][1:]) for i in range(1, 4))
    return {"engine": "points_chain", "output": "total" if kind == "t" else "margin", "lam0": lam, "rho": rho,
            "half_life": hl or None, "lam_mu_frozen": "mufix" in body}  # fmt: skip


def build_spec() -> dict[str, Any]:
    b = c.read_json(BUILD)
    fz = b["frozen"]
    sp = fz["spread"]
    keys = ("terms", "point_q0", "point_beta", "sd_gamma", "prob_a", "prob_b")
    return {
        "id": c.MODEL_ID,
        "working_names": ["ncaab-full-research-model-261128", "ncaab-research-v2"],
        "not_a_promotion": "research only: standalone, not registered, not served; no src / config edit",
        "served_model_input": {
            m: fmm.OPTIONAL_SERVED in b["markets"][m]["terms_final"] for m in ("total", "spread")
        },
        "fit_window": "every <= 2025-26 phase-1 library row (train + validation + holdout); choices on validation",
        "engines": {
            "total": engine_spec(fz["total"]["engine"]),
            "margin": engine_spec(sp["engine"]),
            "cache_names": {"total": fz["total"]["engine"], "margin": sp["engine"]},
            "history": "D1-vs-D1 games on Eastern days strictly before the history cut (forward.pit_cut); "
            "seasons chained 2017-18 ..; each season seeded from last season's final ratings",
        },
        "components": {
            "total": {k: fz["total"][k] for k in keys},
            "spread": {k: sp[k] for k in keys},
            "moneyline": {
                "a": fz["moneyline"]["a"],
                "kappa": fz["moneyline"]["kappa"],
                "use_spread_location": fz["moneyline"]["use_spread_location"],
                "location_fit": {k: fz["moneyline"]["location_fit"][k] for k in keys},
                "engine_only": fz["moneyline"]["engine_only"],
            },
        },
        "constants": {
            "early_games": c.EARLY_GAMES,
            "rest_cap": c.REST_CAP,
            "total_centre": fmm.TOTAL_CENTRE,
            "opener_2027": c.OPENER_2027,
        },
        "objective": "accurate result prediction (CLAUDE.md research objective 2026-11-28): judged on margin / total "
        "error, winner-correct, log-loss / Brier and calibration; the market line is an input only",
        "K": {
            "engines_per_market": 3,
            "terms": {m: len(fmm.TERMS[m]) for m in ("total", "spread")},
            "served_gap": 2,
            "moneyline_location": 1,
        },
        "build_diagnostics_sha256": c.json_sha(BUILD),
    }


def cmd_pin(_a: argparse.Namespace) -> int:
    spec = build_spec()
    c.write_json(fmm.SPEC_PATH, spec)
    sha = c.json_sha(fmm.SPEC_PATH)
    fmm.SPEC_STAMP.write_text(f"{sha}  spec_full_261128.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def cmd_verify_pin(_a: argparse.Namespace) -> int:
    fmm.load_spec(check=True)
    print("ok", c.json_sha(fmm.SPEC_PATH))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("discover", "pin", "verify-pin"):
        sub.add_parser(n)
    a = p.parse_args(argv)
    return {"discover": cmd_discover, "pin": cmd_pin, "verify-pin": cmd_verify_pin}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
