"""Revise ncaab-atlas from the session's findings: NEW ideas only, PRIOR SEASONS ONLY (<= 2025-26). No 2026-27 outcome.

    python fm_revise.py discover     # -> outputs/ncaab/total_261128/revise_discovery.json
    python fm_revise.py prob-gate    # probability-only gate (operator request) -> revise_prob_gate.json

What is new relative to the 81 + 32 + 24 + 31 tests already run (each a pinned, counted choice):
    d2dev            (improved engine D2 - line) / 10: the deviation of the IMPROVED engine (earlier dev tests used a
                     single rating engine). D2 is honest out-of-sample everywhere: train rows are leave-one-season-out
                     within the fit window, evaluation rows come from a fit on the fit window only.
    d2dev_neutral    the same deviation on neutral-site games only (Michigan-type tournament misses)
    d2dev_early      on games where either team has < 8 games (faster early-season information)
    d2dev_conf       on conference games
    team_resid_k10 / team_resid_k30   ONLINE team residual vs the line: per team and season, the shrunk mean
                     sum(actual - line, team-oriented) / (n + k) over the team's games on EARLIER days (updated after
                     each game day; Siena / Tennessee Tech repeat pattern). Spread: home - away; total: mean of both.
    alt_home         home floor at >= 4,000 ft (static venue elevation table, so it exists for every game with a known
                     home arena; zero on neutral floors), and elev_home_kft (continuous, thousands of feet)
    SD terms         1 / sqrt(n_min + 1) (rating uncertainty) and |d2dev| (engine-line disagreement), Gaussian NLL gate
Not new, not re-run: rest / travel / density / form / tempo / availability / polls / coach / roster continuity, line
buckets, months, served mean. Not buildable: 2026-27 returning minutes (n8 is unbuilt on 2026-27 rows; DATA GAP).

Gates: forward stepwise per market and place, fitted on TRAIN, VALIDATION 95% lower bound > 0 (MAE of the result for
the location; win log-loss for the moneyline; NLL for the SD), then HOLDOUT confirmation with the same gate (fit on
train + validation), then walk-forward by season as a diagnostic. Secondary record only: flat 1U at 51c both sides at
the ESPN close + fee (the prior-season proxy) for the side the candidate probability prefers.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from typing import Any

import fm_common as c
import fm_engine2 as e2
import fm_engine_freeze as fez
import fm_factors as ff
import fm_fit as ft
import fm_model as fmm
import fm_pnl as fp
import numpy as np
import pandas as pd

OUT = c.OUT / "revise_discovery.json"
LAB = c.RES / "feature_lab_261127"
if str(LAB) not in sys.path:
    sys.path.append(str(LAB))
LOC = {"spread": ("f:d2dev", "f:d2dev_neutral", "f:d2dev_early", "f:d2dev_conf", "f:team_resid_k10",
                  "f:team_resid_k30", "f:alt_home", "f:elev_home_kft"),
       "total": ("f:d2dev", "f:d2dev_neutral", "f:d2dev_early", "f:d2dev_conf", "f:team_resid_k10",
                 "f:team_resid_k30", "f:alt_home", "f:elev_home_kft")}  # fmt: skip
SD_TERMS = ("f:unc", "f:absdev")
ML = ("f:d2dev", "f:team_resid_k10", "f:alt_home")
PROXY = 0.51


def arena_elev() -> dict[str, float]:
    import build_library as bl

    a = pd.read_parquet(bl.ARENAS)
    return {str(r.espn_id): float(r.arena_elevation) for r in a.itertuples() if pd.notna(r.arena_elevation)}


def team_resid(d: pd.DataFrame, y: str, L: str, k: float, market: str) -> np.ndarray:
    """Online shrunk team residual vs the line, games on earlier days of the same season only."""
    acc: dict[tuple[int, str], list[float]] = defaultdict(lambda: [0.0, 0])
    out = np.full(len(d), np.nan)
    order = np.lexsort((d["event_id"].to_numpy(), d["date"].to_numpy(), d["season"].to_numpy()))
    pending: list[tuple[int, str, float]] = []
    last = None
    for i in order:
        r = d.iloc[i]
        key_day = (int(r["season"]), r["date"])
        if key_day != last:
            for s, t, v in pending:
                acc[(s, t)][0] += v
                acc[(s, t)][1] += 1
            pending, last = [], key_day
        s, h, a = int(r["season"]), str(r["home_team_id"]), str(r["away_team_id"])
        sh, sa = acc[(s, h)], acc[(s, a)]
        rh, ra = sh[0] / (sh[1] + k), sa[0] / (sa[1] + k)
        out[i] = (rh - ra) if market == "spread" else 0.5 * (rh + ra)
        if np.isfinite(r[y]) and np.isfinite(r[L]):
            v = float(r[y] - r[L])
            if market == "spread":
                pending += [(s, h, v), (s, a, -v)]
            else:
                pending += [(s, h, v), (s, a, v)]
    return out


def d2_columns(x: pd.DataFrame, y: str, srv: dict[str, Any], m: str) -> dict[str, np.ndarray]:
    """Honest out-of-sample D2 for each evaluation: 'va' (train rows LOSO within train; validation rows from a train
    fit) and 'ho' (train+val rows LOSO within train+val; holdout rows from a train+val fit)."""
    cols, alpha = srv["inputs"], srv[m]["alpha"]
    out = {}
    for name, fit_mask, ev_mask in (("va", x["window"] == "train", x["window"] == "validation"),
                                    ("ho", x["window"] != "holdout", x["window"] == "holdout")):  # fmt: skip
        v = np.full(len(x), np.nan)
        fo = x[fit_mask]
        v[fit_mask.to_numpy()] = fez.cross_fit(fo.reset_index(drop=True), cols, y, alpha)
        v[ev_mask.to_numpy()] = fez.ridge_predict(fez.ridge_params(fo, cols, y, alpha), x[ev_mask])
        out[name] = v
    return out


def frame(market: str, srv: dict[str, Any], spec: dict[str, Any]) -> pd.DataFrame:
    d, _eng, _lib = e2.frame()
    y, L = ("actual_margin", "line_spread_home") if market == "spread" else ("actual_total", "line_total")
    d["date"] = d["game_date"].astype(str)
    d["n_min"] = d["n_min_e"].astype(float)
    for k in (10.0, 30.0):
        d[f"f:team_resid_k{int(k)}"] = team_resid(d, y, L, k, market) / 10.0
    el = arena_elev()
    he = np.array([el.get(str(h), np.nan) for h in d["home_team_id"]])
    neu = d["neutral"].astype(float).to_numpy() > 0
    d["f:elev_home_kft"] = np.where(neu, 0.0, he / 1000.0)
    d["f:alt_home"] = np.where(neu, 0.0, (he >= 4000).astype(float))
    d.loc[~neu & ~np.isfinite(he), ["f:elev_home_kft", "f:alt_home"]] = np.nan
    x = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True)
    x["L"], x["actual"] = x[L].astype(float), x[y].astype(float)
    x["E"] = x[spec["engines"]["cache_names"]["total" if market == "total" else "margin"]].astype(float)
    x["o"] = np.where(x["actual"] > x["L"], 1.0, np.where(x["actual"] < x["L"], 0.0, np.nan))
    x["o_win"] = np.where(x["actual_margin"] > 0, 1.0, np.where(x["actual_margin"] < 0, 0.0, np.nan))
    x["unc"] = 1.0 / np.sqrt(x["n_min"] + 1.0)
    x.attrs["d2"] = d2_columns(x, y, srv, market)
    return x


def with_dev(x: pd.DataFrame, which: str) -> pd.DataFrame:
    z = x.copy()
    dev = (x.attrs["d2"][which] - z["L"].to_numpy(float)) / 10.0
    early = (z["n_min"] < c.EARLY_GAMES).astype(float)
    z["f:d2dev"] = dev
    z["f:d2dev_neutral"] = dev * z["neutral"].astype(float)
    z["f:d2dev_early"] = dev * early
    z["f:d2dev_conf"] = dev * z["n10_conf_game"].astype(float)
    z["f:unc"] = z["unc"]
    z["f:absdev"] = np.abs(dev)
    return z


def proxy_pnl(p: np.ndarray, o: np.ndarray) -> dict[str, float]:
    side = np.where(p > 0.5, 1.0, np.where(p < 0.5, -1.0, 0.0))
    won = np.where(side == 0, np.nan, np.where(side > 0, o, 1 - o))
    bet = (side != 0) & ~np.isnan(won)
    pnl = fp.pnl_per_unit(np.where(bet, won, np.nan), np.full(len(won), PROXY))
    return {"bets": int(bet.sum()), "win_rate_pct": float(100 * np.nanmean(won[bet])) if bet.any() else None,
            "units": float(pnl[bet].sum()), "roi_pct": float(100 * pnl[bet].mean()) if bet.any() else None}  # fmt: skip


def loc_eval(tr: pd.DataFrame, ev: pd.DataFrame, m: str, terms: list[str]) -> dict[str, np.ndarray]:
    return ft.evaluate(ft.fit_component(tr, m, terms), ev, m)


def location_place(x: pd.DataFrame, m: str) -> dict[str, Any]:
    zv, zh = with_dev(x, "va"), with_dev(x, "ho")
    steps, acc = [], []
    for t in LOC[m]:
        cols = [*acc, t]
        okv = np.isfinite(zv[cols].to_numpy(float)).all(axis=1)
        tr, va = (
            zv[okv & (zv["window"] == "train")].reset_index(drop=True),
            zv[okv & (zv["window"] == "validation")].reset_index(drop=True),
        )
        b, cnd = loc_eval(tr, va, m, list(acc)), loc_eval(tr, va, m, cols)
        g = ft.gate_mae(b["point"], cnd["point"], va["actual"].to_numpy(float), va["date"].to_numpy())
        rec: dict[str, Any] = {"term": t, "tested_with": list(acc), "n_validation": len(va),
                               "validation_mae_gain": {k: g.get(k) for k in ("point", "ci95", "n_days")},
                               "validation_logloss_gain": ft.gate(b["p"], cnd["p"], va["o"].to_numpy(float), va["date"].to_numpy())["point"],
                               "validation_proxy_pnl": proxy_pnl(cnd["p"], va["o"].to_numpy(float))}  # fmt: skip
        if g["pass"]:
            okh = np.isfinite(zh[cols].to_numpy(float)).all(axis=1)
            tr2, ho = (
                zh[okh & (zh["window"] != "holdout")].reset_index(drop=True),
                zh[okh & (zh["window"] == "holdout")].reset_index(drop=True),
            )
            b2, c2 = loc_eval(tr2, ho, m, list(acc)), loc_eval(tr2, ho, m, cols)
            h = ft.gate_mae(b2["point"], c2["point"], ho["actual"].to_numpy(float), ho["date"].to_numpy())
            rec["holdout_mae_gain"] = {k: h.get(k) for k in ("point", "ci95", "n_days")}
            rec["holdout_proxy_pnl"] = proxy_pnl(c2["p"], ho["o"].to_numpy(float))
            rec["accepted"] = bool(h["pass"])
        else:
            rec["accepted"] = False
        steps.append(rec)
        print(
            m,
            "location",
            t,
            round(g["point"], 5),
            [round(v, 5) for v in g["ci95"]],
            rec.get("holdout_mae_gain"),
            rec["accepted"],
            flush=True,
        )
        if rec["accepted"]:
            acc.append(t)
    return {"place": "location", "market": m, "steps": steps, "accepted": acc, "K": len(LOC[m])}


def sd_place(x: pd.DataFrame, m: str) -> dict[str, Any]:
    zv = with_dev(x, "va")
    steps, acc = [], []
    for t in SD_TERMS:
        cols = [*acc, t]
        tr, va = (
            zv[zv["window"] == "train"].reset_index(drop=True),
            zv[zv["window"] == "validation"].reset_index(drop=True),
        )
        gain = ff.sd_fit_eval(tr, va, m, list(acc)) - ff.sd_fit_eval(tr, va, m, cols)
        g = c.boot_day(va["date"].to_numpy(), gain)
        ok = bool(g["ci95"][0] > 0)
        rec: dict[str, Any] = {
            "term": t,
            "validation_nll_gain": {k: g.get(k) for k in ("point", "ci95", "n_days")},
        }
        if ok:
            zh = with_dev(x, "ho")
            tr2, ho = (
                zh[zh["window"] != "holdout"].reset_index(drop=True),
                zh[zh["window"] == "holdout"].reset_index(drop=True),
            )
            h = c.boot_day(
                ho["date"].to_numpy(),
                ff.sd_fit_eval(tr2, ho, m, list(acc)) - ff.sd_fit_eval(tr2, ho, m, cols),
            )
            rec["holdout_nll_gain"] = {k: h.get(k) for k in ("point", "ci95", "n_days")}
            ok = bool(h["ci95"][0] > 0)
        rec["accepted"] = ok
        steps.append(rec)
        print(m, "sd", t, rec, flush=True)
        if ok:
            acc.append(t)
    return {"place": "sd", "market": m, "steps": steps, "accepted": acc, "K": len(SD_TERMS)}


def ml_place(x: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    sg = spec["components"]["spread"]["sd_gamma"]
    steps, acc = [], []
    for t in ML:
        cols = [*acc, t]
        zv = with_dev(x, "va")
        ok = np.isfinite(zv[cols].to_numpy(float)).all(axis=1)
        tr, va = (
            zv[ok & (zv["window"] == "train")].reset_index(drop=True),
            zv[ok & (zv["window"] == "validation")].reset_index(drop=True),
        )
        g = ft.gate(
            ff.ml_fit_eval(tr, va, list(acc), sg),
            ff.ml_fit_eval(tr, va, cols, sg),
            va["o_win"].to_numpy(float),
            va["date"].to_numpy(),
        )
        rec: dict[str, Any] = {
            "term": t,
            "validation_logloss_gain": {k: g.get(k) for k in ("point", "ci95", "n_days")},
        }
        passed = g["pass"]
        if passed:
            zh = with_dev(x, "ho")
            ok2 = np.isfinite(zh[cols].to_numpy(float)).all(axis=1)
            tr2, ho = (
                zh[ok2 & (zh["window"] != "holdout")].reset_index(drop=True),
                zh[ok2 & (zh["window"] == "holdout")].reset_index(drop=True),
            )
            h = ft.gate(
                ff.ml_fit_eval(tr2, ho, list(acc), sg),
                ff.ml_fit_eval(tr2, ho, cols, sg),
                ho["o_win"].to_numpy(float),
                ho["date"].to_numpy(),
            )
            rec["holdout_logloss_gain"] = {k: h.get(k) for k in ("point", "ci95", "n_days")}
            passed = h["pass"]
        rec["accepted"] = bool(passed)
        steps.append(rec)
        print("moneyline", t, rec, flush=True)
        if passed:
            acc.append(t)
    return {"place": "moneyline", "market": "moneyline", "steps": steps, "accepted": acc, "K": len(ML)}


def walk_forward(x: pd.DataFrame, m: str, terms: list[str], srv: dict[str, Any]) -> dict[str, Any]:
    """Diagnostic for accepted location terms: fit on seasons < s (D2 LOSO inside), evaluate season s."""
    y = "actual_margin" if m == "spread" else "actual_total"
    out = {}
    for s in sorted(x["season"].unique())[2:]:
        fo, te = x[x["season"] < s].reset_index(drop=True), x[x["season"] == s].reset_index(drop=True)
        d2f = fez.cross_fit(fo, srv["inputs"], y, srv[m]["alpha"])
        d2t = fez.ridge_predict(fez.ridge_params(fo, srv["inputs"], y, srv[m]["alpha"]), te)
        fo.attrs["d2"], te.attrs["d2"] = {"va": d2f}, {"va": d2t}
        a, b = with_dev(fo, "va"), with_dev(te, "va")
        ok_a, ok_b = (
            np.isfinite(a[terms].to_numpy(float)).all(1),
            np.isfinite(b[terms].to_numpy(float)).all(1),
        )
        a, b = a[ok_a].reset_index(drop=True), b[ok_b].reset_index(drop=True)
        p0, p1 = loc_eval(a, b, m, [])["point"], loc_eval(a, b, m, terms)["point"]
        out[str(s)] = {
            "n": len(b),
            "mae_gain": float(np.mean(np.abs(b["actual"] - p0) - np.abs(b["actual"] - p1))),
        }
    return out


def cmd_discover(_a: argparse.Namespace) -> int:
    spec = fmm.load_spec()
    srv = c.read_json(c.OUT / "engine2_servable.json")
    res: dict[str, Any] = {
        "model_id": c.MODEL_ID,
        "outcome_window": "<= 2025-26 only",
        "places": [],
        "coverage": {},
    }
    for m in ("spread", "total"):
        x = frame(m, srv, spec)
        z = with_dev(x, "va")
        res["coverage"][m] = {t: float(np.isfinite(z[t].to_numpy(float)).mean()) for t in LOC[m]}
        loc = location_place(x, m)
        if loc["accepted"]:
            loc["walk_forward"] = walk_forward(x, m, loc["accepted"], srv)
        res["places"] += [loc, sd_place(x, m)]
        if m == "spread":
            res["places"].append(ml_place(x, spec))
    res["K"] = sum(p["K"] for p in res["places"])
    res["adopted"] = {f"{p['market']}:{p['place']}": p["accepted"] for p in res["places"] if p["accepted"]}
    res["not_built"] = {"returning_minutes_2027": "n8 continuity columns are unbuilt on 2026-27 rows (DATA GAP)",
                        "faster_early_updates": "covered by the 39-engine blend (lam0 2 vs 5, Kalman q, half-lives) in fm_engine2"}  # fmt: skip
    c.write_json(OUT, res)
    print("K", res["K"], "adopted", res["adopted"])
    return 0


PROB = c.OUT / "revise_prob_gate.json"


def prob_place(x: pd.DataFrame, m: str) -> dict[str, Any]:
    """Probability-only opinion (operator request 2026-11-28: a calibrated deviation from the line where prior seasons
    show it is real). Rule fixed before the saved log-loss numbers were looked at: the point stays at the line; a term
    enters the probability location only if over / cover log-loss improves on VALIDATION (95% LB > 0, train fit) AND
    on HOLDOUT (train + validation fit). Forward stepwise over the same 8 candidates as the location place."""
    zv, zh = with_dev(x, "va"), with_dev(x, "ho")
    steps, acc = [], []
    for t in LOC[m]:
        cols = [*acc, t]
        okv = np.isfinite(zv[cols].to_numpy(float)).all(axis=1)
        tr, va = (
            zv[okv & (zv["window"] == "train")].reset_index(drop=True),
            zv[okv & (zv["window"] == "validation")].reset_index(drop=True),
        )
        g = ft.gate(
            loc_eval(tr, va, m, list(acc))["p"],
            loc_eval(tr, va, m, cols)["p"],
            va["o"].to_numpy(float),
            va["date"].to_numpy(),
        )
        rec: dict[str, Any] = {"term": t, "tested_with": list(acc), "validation_logloss_gain": {k: g.get(k) for k in ("point", "ci95", "n_days")},
                               "validation_proxy_pnl": proxy_pnl(loc_eval(tr, va, m, cols)["p"], va["o"].to_numpy(float))}  # fmt: skip
        ok = g["pass"]
        if ok:
            okh = np.isfinite(zh[cols].to_numpy(float)).all(axis=1)
            tr2, ho = (
                zh[okh & (zh["window"] != "holdout")].reset_index(drop=True),
                zh[okh & (zh["window"] == "holdout")].reset_index(drop=True),
            )
            c2 = loc_eval(tr2, ho, m, cols)
            h = ft.gate(
                loc_eval(tr2, ho, m, list(acc))["p"], c2["p"], ho["o"].to_numpy(float), ho["date"].to_numpy()
            )
            rec["holdout_logloss_gain"] = {k: h.get(k) for k in ("point", "ci95", "n_days")}
            rec["holdout_proxy_pnl"] = proxy_pnl(c2["p"], ho["o"].to_numpy(float))
            ok = h["pass"]
        rec["accepted"] = bool(ok)
        steps.append(rec)
        print(
            m,
            "prob",
            t,
            round(g["point"], 6),
            [round(v, 6) for v in g["ci95"]],
            rec.get("holdout_logloss_gain"),
            ok,
            flush=True,
        )
        if ok:
            acc.append(t)
    return {"place": "probability_only", "market": m, "steps": steps, "accepted": acc, "K": len(LOC[m])}


def prior_d2_bias(x: pd.DataFrame, m: str) -> dict[str, Any]:
    """Finding (1): out-of-sample D2 minus line on prior early-season rows (validation fit on train) vs the rest."""
    z = with_dev(x, "va")
    va = z[z["window"] == "validation"]
    early = va["n_min"] < c.EARLY_GAMES
    dev = 10 * va["f:d2dev"]
    return {"early_mean_d2_minus_line": float(dev[early].mean()), "rest_mean_d2_minus_line": float(dev[~early].mean()),
            "early_mean_actual_minus_line": float((va["actual"] - va["L"])[early].mean()), "n_early": int(early.sum())}  # fmt: skip


def cmd_prob_gate(_a: argparse.Namespace) -> int:
    spec = fmm.load_spec()
    srv = c.read_json(c.OUT / "engine2_servable.json")
    out: dict[str, Any] = {"rule": "point stays at the line; probability term only if over/cover log-loss 95% LB > 0 on "
                                   "validation AND holdout", "places": [], "prior_d2_bias": {}}  # fmt: skip
    for m in ("spread", "total"):
        x = frame(m, srv, spec)
        out["places"].append(prob_place(x, m))
        out["prior_d2_bias"][m] = prior_d2_bias(x, m)
        print(m, out["prior_d2_bias"][m], flush=True)
    out["K"] = sum(p["K"] for p in out["places"])
    out["adopted"] = {p["market"]: p["accepted"] for p in out["places"] if p["accepted"]}
    c.write_json(PROB, out)
    print("adopted", out["adopted"])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    sub.add_parser("prob-gate")
    a = p.parse_args(argv)
    return {"discover": cmd_discover, "prob-gate": cmd_prob_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
