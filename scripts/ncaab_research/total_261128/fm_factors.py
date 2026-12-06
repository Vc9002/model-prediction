"""Pre-game factor search for ncaab-atlas on PRIOR SEASONS ONLY (<= 2025-26). No 2026-27 outcome is read.

    python fm_factors.py discover      # -> outputs/ncaab/total_261128/factors_discovery.json
    python fm_factors.py confirm       # holdout + walk-forward check of every validation pass -> factors_confirmation.json

Candidate factors (all pre-game, all from stored local data: the phase-1 library columns, built with history strictly
before each game, and the cached event lists):

    rest / back-to-back      rest_days (phase-1), b2b = rest <= 1 day
    travel / road trip       away travel km and time-zone change (n11), consecutive road / neutral games (events)
    schedule density         games in the last 7 days (n11)
    player availability      P1 previous-game availability (n7: roster minutes share out, top player out). Known at
                             decision time because it is built from the previous game's box. Dated injury reports
                             are a DATA GAP (not stored locally).
    rating instability       early (< 8 games played) indicator
    recent form              EWMA minus season mean of margins (n9)
    tempo mismatch           |tempo difference| (n5)
    neutral site, conference neutral flag, conference game (n10)

Each factor is tested in four places, each with its own pre-declared, result-accuracy gate (date-clustered 95% lower
bound above 0 on VALIDATION, fitted on TRAIN only, rows where the factor exists):

    location   line-anchored point / probability location (total, spread)     gate: MAE of the result
    sd         heteroscedastic SD (|factor| as an extra SD covariate)          gate: Gaussian NLL of the result
    engine     engine-only fallback mean (result = q0 + q1 engine + b factor)  gate: MAE of the result
    moneyline  P(home win) = Phi((L + b factor) / (kappa s))                    gate: win log-loss

Forward stepwise inside each place in the listed order. A factor accepted in a place is then checked walk-forward by
season (fit on seasons < s), as a diagnostic.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import fm_common as c
import fm_fit as ft
import fm_model as fmm
import fm_prior as fpr
import numpy as np
import pandas as pd

OUT = c.OUT / "factors_discovery.json"
CONFIRM = c.OUT / "factors_confirmation.json"
LIB_COLS = ("rest_days_h", "rest_days_a", "n11_travel_km_a", "n11_tz_change_a", "n11_games_last7_h", "n11_games_last7_a",
            "n7_roster_minutes_share_out_prev1_h", "n7_roster_minutes_share_out_prev1_a", "n7_top1_out_prev1_h",
            "n7_top1_out_prev1_a", "n9_ewma_minus_mean_h", "n9_ewma_minus_mean_a", "n5_tempo_absdiff",
            "n10_conf_game")  # fmt: skip
# factor -> (market orientation). Spread / moneyline factors are home-minus-away; total factors are game-level sums.
FACTORS: dict[str, tuple[str, ...]] = {
    "spread": (
        "f:b2b_diff",
        "f:rest_diff",
        "f:travel_a",
        "f:tz_a",
        "f:roadtrip_diff",
        "f:density_diff",
        "f:avail_out_diff",
        "f:top1_out_diff",
        "f:form_diff",
        "f:early",
        "f:tempo",
        "f:neutral",
        "f:conf",
    ),
    "total": (
        "f:b2b_any",
        "f:rest_min",
        "f:travel_a",
        "f:tz_a",
        "f:roadtrip_sum",
        "f:density_sum",
        "f:avail_out_sum",
        "f:top1_out_sum",
        "f:form_sum",
        "f:early",
        "f:tempo",
        "f:neutral",
        "f:conf",
    ),
}
SD_FACTORS = ("f:b2b_any", "f:travel_a", "f:roadtrip_sum", "f:density_sum", "f:avail_out_sum", "f:form_abs",
              "f:tempo", "f:conf")  # fmt: skip


def road_streak(events: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    """(event id, team) -> consecutive games NOT on the team's home floor immediately before this game."""
    by_team: dict[tuple[int, str], list[tuple[str, str, bool]]] = defaultdict(list)
    for e in events:
        for side in ("home", "away"):
            t = str(e[side].get("team") or "")
            if t:
                home_floor = side == "home" and not e["neutral"]
                by_team[(int(e["season"]), t)].append((str(e["start"]), str(e["eid"]), home_floor))
    out: dict[tuple[str, str], int] = {}
    for (_s, t), lst in by_team.items():
        lst.sort()
        run = 0
        for _st, eid, home_floor in lst:
            out[(eid, t)] = run
            run = 0 if home_floor else run + 1
    return out


def factor_columns(d: pd.DataFrame, streak: dict[tuple[str, str], int] | None = None) -> pd.DataFrame:
    """Outcome-free factor columns (scaled to roughly unit size). NaN = missing input (the factor is not called)."""
    x = d.copy()
    g = {k: x[k].astype(float) for k in LIB_COLS if k in x}
    rh, ra = g["rest_days_h"].clip(upper=c.REST_CAP), g["rest_days_a"].clip(upper=c.REST_CAP)
    x["f:b2b_diff"] = (rh <= 1).astype(float) - (ra <= 1).astype(float)
    x["f:b2b_any"] = ((rh <= 1) | (ra <= 1)).astype(float).where(rh.notna() & ra.notna())
    x["f:rest_diff"] = (rh - ra) / c.REST_CAP
    x["f:rest_min"] = (np.minimum(rh, ra) - 3.0) / c.REST_CAP
    x["f:travel_a"] = g["n11_travel_km_a"] / 1000.0
    x["f:tz_a"] = g["n11_tz_change_a"]
    x["f:density_diff"] = g["n11_games_last7_h"] - g["n11_games_last7_a"]
    x["f:density_sum"] = g["n11_games_last7_h"] + g["n11_games_last7_a"] - 3.0
    x["f:avail_out_diff"] = (
        g["n7_roster_minutes_share_out_prev1_h"] - g["n7_roster_minutes_share_out_prev1_a"]
    ) * 10
    x["f:avail_out_sum"] = (
        g["n7_roster_minutes_share_out_prev1_h"] + g["n7_roster_minutes_share_out_prev1_a"]
    ) * 10
    x["f:top1_out_diff"] = g["n7_top1_out_prev1_h"] - g["n7_top1_out_prev1_a"]
    x["f:top1_out_sum"] = g["n7_top1_out_prev1_h"] + g["n7_top1_out_prev1_a"]
    x["f:form_diff"] = (g["n9_ewma_minus_mean_h"] - g["n9_ewma_minus_mean_a"]) / 10.0
    x["f:form_sum"] = (g["n9_ewma_minus_mean_h"] + g["n9_ewma_minus_mean_a"]) / 10.0
    x["f:form_abs"] = x["f:form_diff"].abs()
    x["f:tempo"] = g["n5_tempo_absdiff"] / 10.0
    x["f:conf"] = g["n10_conf_game"]
    x["f:early"] = (x["n_min"].astype(float) < c.EARLY_GAMES).astype(float)
    x["f:neutral"] = x["neutral"].astype(float)
    if streak is not None:
        sh = [streak.get((str(e), str(h))) for e, h in zip(x["event_id"], x["home_team_id"], strict=True)]
        sa = [streak.get((str(e), str(a))) for e, a in zip(x["event_id"], x["away_team_id"], strict=True)]
        sh, sa = pd.Series(sh, index=x.index, dtype=float), pd.Series(sa, index=x.index, dtype=float)
        x["f:roadtrip_diff"] = (sh.clip(upper=5) - sa.clip(upper=5)) / 5.0
        x["f:roadtrip_sum"] = (sh.clip(upper=5) + sa.clip(upper=5)) / 5.0
    return x


def prior_with_factors() -> pd.DataFrame:
    prior = fpr.prior_frame()
    _rule, j = c.fw.phase1_joined()
    j = j.loc[:, ~j.columns.duplicated()]
    lib = j[["event_id", *LIB_COLS]].assign(event_id=lambda z: z["event_id"].astype(str))
    prior = prior.merge(lib, on="event_id", how="left")
    return factor_columns(prior, road_streak(list(fpr.load_events().values())))


def _nll(a: np.ndarray, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.log(s) + 0.5 * ((a - mu) / s) ** 2


def sd_fit_eval(tr: pd.DataFrame, va: pd.DataFrame, market: str, extra: list[str]) -> np.ndarray:
    """Validation Gaussian NLL of the result about the line (the pinned point) with SD covariates + |extra|."""

    def Z(d: pd.DataFrame) -> np.ndarray:
        base = fmm.sd_matrix(market, d)
        return np.column_stack([base, *[d[f].abs().to_numpy(float) for f in extra]]) if extra else base

    g = ft.fit_sd((tr["actual"] - tr["L"]).to_numpy(float), Z(tr))
    s = np.exp(np.clip(Z(va) @ np.asarray(g), -5, 5))
    return _nll(va["actual"].to_numpy(float), va["L"].to_numpy(float), s)


def engine_fit_eval(tr: pd.DataFrame, va: pd.DataFrame, extra: list[str]) -> np.ndarray:
    def X(d: pd.DataFrame) -> np.ndarray:
        return np.column_stack([d["E"].to_numpy(float), *[d[f].to_numpy(float) for f in extra]])

    q0, b = ft.fit_point(X(tr), tr["actual"].to_numpy(float))
    return q0 + X(va) @ np.asarray(b)


def ml_fit_eval(tr: pd.DataFrame, va: pd.DataFrame, extra: list[str], sd_gamma: list[float]) -> np.ndarray:
    from scipy import optimize

    def parts(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = np.exp(np.clip(fmm.sd_matrix("spread", d) @ np.asarray(sd_gamma), -5, 5))
        X = np.column_stack([d[f].to_numpy(float) for f in extra]) if extra else np.zeros((len(d), 0))
        return d["L"].to_numpy(float), X, s

    L, X, s = parts(tr)
    o = tr["o_win"].to_numpy(float)
    ok = ~np.isnan(o)

    def nll(th: np.ndarray) -> float:
        z = (L[ok] + (X[ok] @ th[1:] if X.shape[1] else 0.0)) / (np.exp(th[0]) * s[ok])
        return float(c.logloss(c.ncdf(z), o[ok]).sum())

    th = optimize.minimize(nll, np.zeros(1 + X.shape[1]), method="L-BFGS-B").x
    L2, X2, s2 = parts(va)
    return c.ncdf((L2 + (X2 @ th[1:] if X2.shape[1] else 0.0)) / (np.exp(th[0]) * s2))


def stepwise(place: str, market: str, f: pd.DataFrame, cands: tuple[str, ...], spec: dict[str, Any]) -> dict:
    """Forward stepwise in one place; each candidate compared with the accepted set on rows where every used factor
    exists (train fit, validation gate)."""
    accepted: list[str] = []
    steps = []
    for t in cands:
        cols = [*accepted, t]
        ok = np.isfinite(f[cols].to_numpy(float)).all(axis=1)
        tr = f[ok & (f["window"] == "train")].reset_index(drop=True)
        va = f[ok & (f["window"] == "validation")].reset_index(drop=True)
        a, days = va["actual"].to_numpy(float), va["date"].to_numpy()
        if place == "location":
            base = ft.evaluate(ft.fit_component(tr, market, list(accepted)), va, market)["point"]
            cand = ft.evaluate(ft.fit_component(tr, market, cols), va, market)["point"]
            g = ft.gate_mae(base, cand, a, days)
        elif place == "engine":
            g = ft.gate_mae(engine_fit_eval(tr, va, list(accepted)), engine_fit_eval(tr, va, cols), a, days)
        elif place == "sd":
            x = sd_fit_eval(tr, va, market, list(accepted)) - sd_fit_eval(tr, va, market, cols)
            g = c.boot_day(days, x)
            g["pass"] = bool(g.get("n") and g["ci95"][0] > 0)
        else:
            sg = spec["components"]["spread"]["sd_gamma"]
            g = ft.gate(ml_fit_eval(tr, va, list(accepted), sg), ml_fit_eval(tr, va, cols, sg),
                        va["o_win"].to_numpy(float), days)  # fmt: skip
        steps.append({"factor": t, "tested_with": list(accepted), "n_validation": len(va),
                      "gain": {k: g.get(k) for k in ("point", "ci95", "p_two_sided", "n_days")}, "accepted": g["pass"]})  # fmt: skip
        if g["pass"]:
            accepted.append(t)
    return {"place": place, "market": market, "gate": {"location": "validation MAE gain", "engine": "validation MAE gain",
            "sd": "validation Gaussian NLL gain", "moneyline": "validation win log-loss gain"}[place],
            "steps": steps, "accepted": accepted, "K": len(cands)}  # fmt: skip


def walk_forward(place: str, market: str, f: pd.DataFrame, accepted: list[str]) -> dict[str, Any]:
    out = {}
    ok = np.isfinite(f[accepted].to_numpy(float)).all(axis=1)
    g = f[ok]
    for s in sorted(g["season"].unique())[2:]:
        tr, te = g[g["season"] < s].reset_index(drop=True), g[g["season"] == s].reset_index(drop=True)
        a = te["actual"].to_numpy(float)
        if place == "location":
            b0 = ft.evaluate(ft.fit_component(tr, market, []), te, market)["point"]
            b1 = ft.evaluate(ft.fit_component(tr, market, accepted), te, market)["point"]
        else:
            b0, b1 = engine_fit_eval(tr, te, []), engine_fit_eval(tr, te, accepted)
        out[str(s)] = {"n": len(te), "mae_gain": float(np.mean(np.abs(a - b0) - np.abs(a - b1)))}
    return out


def cmd_discover(_a: argparse.Namespace) -> int:
    spec = fmm.load_spec()
    prior = prior_with_factors()
    res: dict[str, Any] = {"model_id": c.MODEL_ID, "spec_at_search": c.json_sha(fmm.SPEC_PATH),
                           "outcome_window": "<= 2025-26 only", "coverage": {}, "places": []}  # fmt: skip
    for m in ("total", "spread"):
        f = fpr.market_frame(prior, m, spec["engines"]["cache_names"]["total" if m == "total" else "margin"])
        res["coverage"][m] = {k: float(np.isfinite(f[k].to_numpy(float)).mean()) for k in FACTORS[m]}
        for place, cands in (("location", FACTORS[m]), ("sd", SD_FACTORS), ("engine", FACTORS[m])):
            r = stepwise(place, m, f, cands, spec)
            if r["accepted"] and place in ("location", "engine"):
                r["walk_forward"] = walk_forward(place, m, f, r["accepted"])
            res["places"].append(r)
            print(m, place, "accepted", r["accepted"], flush=True)
        if m == "spread":
            fw_ = f.assign(o_win=np.where(f["actual"] > 0, 1.0, np.where(f["actual"] < 0, 0.0, np.nan)))
            r = stepwise("moneyline", "moneyline", fw_, FACTORS["spread"], spec)
            res["places"].append(r)
            print("moneyline accepted", r["accepted"], flush=True)
    res["K_total"] = sum(p["K"] for p in res["places"])
    res["any_location_factor_accepted"] = any(
        p["accepted"] for p in res["places"] if p["place"] in ("location", "moneyline")
    )
    res["data_gaps"] = ["dated pre-game injury reports (only previous-game availability n7 is stored)",
                        "arena altitude / venue capacity beyond the n11 elevation proxy",
                        "2026-27 conference ids on ledger rows (the conference flag is rebuilt from the ESPN schedule)"]  # fmt: skip
    c.write_json(OUT, res)
    print("K", res["K_total"], "->", OUT)
    return 0


def cmd_confirm(_a: argparse.Namespace) -> int:
    """Holdout (fit train + validation) and walk-forward (fit seasons < s) for every place with a validation pass.
    Adoption needs the same gate as selection on the holdout (95% lower bound > 0) AND a positive mean
    walk-forward gain; this confirmation step was added after
    the validation passes were seen (stated in the doc), and it only ever removes factors."""
    disc = c.read_json(OUT)
    spec = fmm.load_spec()
    prior = prior_with_factors()
    out: dict[str, Any] = {
        "rule": "adopt only if holdout gain 95% LB > 0 AND mean walk-forward gain > 0",
        "places": [],
    }
    sg = spec["components"]["spread"]["sd_gamma"]
    for p in disc["places"]:
        if not p["accepted"]:
            continue
        m = "spread" if p["market"] == "moneyline" else p["market"]
        f = fpr.market_frame(prior, m, spec["engines"]["cache_names"]["total" if m == "total" else "margin"])
        f = f.assign(o_win=np.where(f["actual"] > 0, 1.0, np.where(f["actual"] < 0, 0.0, np.nan)))
        cols = list(p["accepted"])
        g = f[np.isfinite(f[cols].to_numpy(float)).all(axis=1)].reset_index(drop=True)

        def gain(
            tr: pd.DataFrame, te: pd.DataFrame, place: str = p["place"], cols: list[str] = cols
        ) -> np.ndarray:
            a = te["actual"].to_numpy(float)
            if place == "moneyline":
                o = te["o_win"].to_numpy(float)
                k = ~np.isnan(o)
                return c.logloss(ml_fit_eval(tr, te, [], sg)[k], o[k]) - c.logloss(
                    ml_fit_eval(tr, te, cols, sg)[k], o[k]
                )
            if place == "engine":
                return np.abs(a - engine_fit_eval(tr, te, [])) - np.abs(a - engine_fit_eval(tr, te, cols))
            raise ValueError(place)

        tr, ho = g[g["window"] != "holdout"], g[g["window"] == "holdout"].reset_index(drop=True)
        x = gain(tr, ho)
        days = (
            ho["date"].to_numpy()
            if p["place"] != "moneyline"
            else ho["date"].to_numpy()[~np.isnan(ho["o_win"].to_numpy(float))]
        )
        hb = c.boot_day(days, x)
        wf = {str(s): float(gain(g[g["season"] < s], g[g["season"] == s].reset_index(drop=True)).mean())
              for s in sorted(g["season"].unique())[2:]}  # fmt: skip
        adopt = bool(hb["ci95"][0] > 0 and np.mean(list(wf.values())) > 0)
        out["places"].append({"market": p["market"], "place": p["place"], "factors": cols,
                              "holdout_gain": {k: hb.get(k) for k in ("point", "ci95", "n", "n_days")},
                              "walk_forward_gain": wf, "adopted": adopt})  # fmt: skip
        print(
            p["market"],
            p["place"],
            cols,
            "holdout",
            hb["point"],
            hb["ci95"],
            "wf",
            wf,
            "adopt",
            adopt,
            flush=True,
        )
    out["any_adopted"] = any(x["adopted"] for x in out["places"])
    out["spec_unchanged"] = not out["any_adopted"]
    c.write_json(CONFIRM, out)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    sub.add_parser("confirm")
    a = p.parse_args(argv)
    return {"discover": cmd_discover, "confirm": cmd_confirm}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
