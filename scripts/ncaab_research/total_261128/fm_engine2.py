"""Can ncaab-atlas's OWN engine (no line input) predict results better than the line? PRIOR SEASONS ONLY (<= 2025-26).

    python fm_engine2.py discover     # -> outputs/ncaab/total_261128/engine2_discovery.json
    python fm_engine2.py blend        # line + w x (E2 - line): does the improved engine add to the line? -> engine2_blend.json
    python fm_engine2.py servable     # E2 refit on inputs buildable on 2026-27 (coverage >= 90%, outcome-free) -> engine2_servable.json
    python fm_engine2.py moneyline    # E2 margin -> P(home win) vs the line-implied atlas moneyline -> engine2_moneyline.json

No 2026-27 outcome is read. Candidates (pre-declared, K counted), each predicting the margin and the total WITHOUT any
line, served-model or outcome column:

    E0  the pinned engine-only fit (LAD on one engine)                                      baseline
    E1  ridge blend of every cached engine output (39 ratings variants: ridge / Kalman / points, carry-over priors,
        conference shrinkage, recency half-lives, margin caps), fitted on TRAIN
    E2  ridge on E1's engines + every phase-1 pre-game library column (opponent-adjusted four factors / efficiency,
        tempo, trend windows, rest, travel, density, form, availability, roster continuity, AP poll, ...)
    E3  gradient-boosted trees on the same inputs (3 pre-declared settings, best on VALIDATION)
    E4  E3 with per-team home-court and games-played shrinkage features added (n_min, early, team-level venue split)

Gates (date-clustered bootstrap, 95% lower bound > 0):
    G_line   candidate MAE beats the LINE (the line-anchored base) on VALIDATION and on HOLDOUT
    G_engine candidate MAE beats E0 on VALIDATION and HOLDOUT (an engine improvement even if the line still wins)
Moneyline: P(home win) = Phi(pred / s) with s fitted on TRAIN; log-loss vs the line-implied atlas moneyline.
"""

from __future__ import annotations

import argparse
from typing import Any

import fm_common as c
import fm_fit as ft
import fm_model as fmm
import fm_prior as fpr
import numpy as np
import pandas as pd

OUT = c.OUT / "engine2_discovery.json"
EXCLUDE_PREFIX = ("line_", "open_", "served_", "y_a_", "y_b_", "miss_")
EXCLUDE = {"event_id", "season", "game_date", "start_utc", "home_team_id", "away_team_id", "home_team", "away_team",
           "home_conf_id", "away_conf_id", "window", "line_source", "served_source", "src_box_both",
           "src_player_both", "src_poll", "line_n_providers", "tier_pair", "n15_team_mapped_home",
           "n15_team_mapped_away"}  # fmt: skip
GBM_GRID = ({"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 100},
            {"max_iter": 600, "learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 200},
            {"max_iter": 200, "learning_rate": 0.08, "max_leaf_nodes": 7, "min_samples_leaf": 50})  # fmt: skip
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def frame() -> tuple[pd.DataFrame, list[str], list[str]]:
    _rule, j = c.fw.phase1_joined()
    j = j.loc[:, ~j.columns.duplicated()].copy()
    j["event_id"] = j["event_id"].astype(str)
    eng = pd.read_parquet(fpr.ENGINE_CACHE).rename(columns={"key": "event_id"})
    eng["event_id"] = eng["event_id"].astype(str)
    d = j.merge(eng, on="event_id", how="left")
    p = fpr.prior_frame()[
        ["event_id", "actual_margin", "actual_total", "rest_h", "rest_a", "dso", "month", "date"]
    ]
    d = d.merge(p, on="event_id", how="left")
    eng_cols = [x for x in eng.columns if x.startswith(("m_", "t_"))]
    lib = [x for x in j.columns if x not in EXCLUDE and not x.startswith(EXCLUDE_PREFIX)
           and pd.api.types.is_numeric_dtype(j[x]) and x not in eng_cols]  # fmt: skip
    d["neutral"] = d["neutral"].astype(float)
    d["n_min_e"] = np.minimum(d["n_h"], d["n_a"])
    return d, eng_cols, sorted(set(lib) | {"n_h", "n_a", "n_min_e", "rest_h", "rest_a", "dso", "month"})


def team_venue(d: pd.DataFrame) -> pd.DataFrame:
    """Per-team home-court proxy, PIT: the team's mean home-floor margin minus its mean road margin over its games
    strictly before this game in the season, shrunk n / (n + 10) (E4 only)."""
    rows = []
    for e in sorted(d.itertuples(), key=lambda r: (r.season, r.date, r.event_id)):
        rows.append((e.season, e.date, e.event_id, str(e.home_team_id), str(e.away_team_id), bool(e.neutral),
                     float(e.actual_margin)))  # fmt: skip
    acc: dict[tuple[int, str], list[float]] = {}
    out_h, out_a, pend = {}, {}, []
    last_date = None
    for s, dt, eid, h, a, neu, m in rows:
        if dt != last_date:  # games of earlier days become visible only on a later day
            for s2, h2, a2, neu2, m2 in pend:
                if not neu2 and np.isfinite(m2):
                    acc.setdefault((s2, h2), [0, 0.0, 0, 0.0])
                    acc.setdefault((s2, a2), [0, 0.0, 0, 0.0])
                    acc[(s2, h2)][0] += 1
                    acc[(s2, h2)][1] += m2
                    acc[(s2, a2)][2] += 1
                    acc[(s2, a2)][3] += -m2
            pend, last_date = [], dt
        for t, store in ((h, out_h), (a, out_a)):
            v = acc.get((s, t), [0, 0.0, 0, 0.0])
            n = min(v[0], v[2])
            store[eid] = 0.0 if n == 0 else (v[1] / v[0] - v[3] / v[2]) * n / (n + 10)
        pend.append((s, h, a, neu, m))
    return pd.DataFrame(
        {"event_id": list(out_h), "tv_home": list(out_h.values()), "tv_away": [out_a[k] for k in out_h]}
    )


def fit_ridge(tr: pd.DataFrame, cols: list[str], y: str, alpha: float):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = tr[cols].to_numpy(float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(
        np.where(np.isnan(X), med, X), tr[y].to_numpy(float)
    )

    def pred(d: pd.DataFrame) -> np.ndarray:
        Z = d[cols].to_numpy(float)
        return m.predict(np.where(np.isnan(Z), med, Z))

    return pred


def fit_gbm(tr: pd.DataFrame, cols: list[str], y: str, params: dict[str, Any]):
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(loss="absolute_error", random_state=17, **params)
    m.fit(tr[cols].to_numpy(float), tr[y].to_numpy(float))
    return lambda d: m.predict(d[cols].to_numpy(float))


def gate(d: pd.DataFrame, y: str, base: np.ndarray, cand: np.ndarray) -> dict[str, Any]:
    a = d[y].to_numpy(float)
    g = c.boot_day(d["date"].to_numpy(), np.abs(a - base) - np.abs(a - cand))
    g["pass"] = bool(g["ci95"][0] > 0)
    return {k: g[k] for k in ("point", "ci95", "pass", "n", "n_days")}


def metrics(d: pd.DataFrame, y: str, p: np.ndarray) -> dict[str, float]:
    e = d[y].to_numpy(float) - p
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())), "bias": float(e.mean())}


def cmd_discover(_a: argparse.Namespace) -> int:
    spec = fmm.load_spec()
    d, eng_cols, lib = frame()
    d = d.merge(team_venue(d), on="event_id", how="left")
    res: dict[str, Any] = {"model_id": c.MODEL_ID, "outcome_window": "<= 2025-26 only", "n_engine_cols": len(eng_cols),
                           "n_library_cols": len(lib), "library_cols": lib, "markets": {}}  # fmt: skip
    K = 0
    for m, y, L, ecol in (
        ("spread", "actual_margin", "line_spread_home", "margin"),
        ("total", "actual_total", "line_total", "total"),
    ):
        x = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True)
        tr, va, ho = (x[x["window"] == w].reset_index(drop=True) for w in ("train", "validation", "holdout"))
        trva = x[x["window"] != "holdout"].reset_index(drop=True)
        ec = [k for k in eng_cols if k.startswith("m_" if m == "spread" else "t_")]
        if m == "total":
            ec += [k for k in eng_cols if k.startswith("m_")][:0]
        e0 = spec["components"]["total" if m == "total" else "spread"]["engine_only"]
        e0col = spec["engines"]["cache_names"][ecol]

        def E0(dd: pd.DataFrame, e0: dict = e0, e0col: str = e0col) -> np.ndarray:
            return e0["q0"] + e0["q1"] * dd[e0col].to_numpy(float)

        cands: dict[str, dict[str, Any]] = {}
        # E1 ridge over engines
        best = None
        for al in RIDGE_ALPHAS:
            K += 1
            f = fit_ridge(tr, ec, y, al)
            mae = metrics(va, y, f(va))["mae"]
            if best is None or mae < best[0]:
                best = (mae, al)
        cands["E1_ridge_engines"] = {"cols": ec, "kind": "ridge", "param": best[1]}
        feats = ec + lib
        best = None
        for al in RIDGE_ALPHAS:
            K += 1
            mae = metrics(va, y, fit_ridge(tr, feats, y, al)(va))["mae"]
            if best is None or mae < best[0]:
                best = (mae, al)
        cands["E2_ridge_engines_library"] = {"cols": feats, "kind": "ridge", "param": best[1]}
        for name, cols in (
            ("E3_gbm_engines_library", feats),
            ("E4_gbm_plus_team_venue", [*feats, "tv_home", "tv_away"]),
        ):
            best = None
            for gi, gp in enumerate(GBM_GRID):
                K += 1
                mae = metrics(va, y, fit_gbm(tr, cols, y, gp)(va))["mae"]
                print(m, name, gi, round(mae, 4), flush=True)
                if best is None or mae < best[0]:
                    best = (mae, gi)
            cands[name] = {"cols": cols, "kind": "gbm", "param": best[1]}
        out: dict[str, Any] = {"line": {}, "E0": {}, "candidates": {}}
        for w, dd in (("validation", va), ("holdout_PROVISIONAL", ho)):
            out["line"][w] = metrics(dd, y, dd[L].to_numpy(float))
            out["E0"][w] = metrics(dd, y, E0(dd))
        for name, cd in cands.items():
            rec: dict[str, Any] = {"kind": cd["kind"], "param": cd["param"], "n_inputs": len(cd["cols"])}
            # validation: fit on train; holdout: refit on train + validation (same choice)
            for w, fit_on, dd in (("validation", tr, va), ("holdout_PROVISIONAL", trva, ho)):
                f = (fit_ridge(fit_on, cd["cols"], y, cd["param"]) if cd["kind"] == "ridge"
                     else fit_gbm(fit_on, cd["cols"], y, GBM_GRID[cd["param"]]))  # fmt: skip
                p = f(dd)
                rec[w] = {**metrics(dd, y, p), "vs_line": gate(dd, y, dd[L].to_numpy(float), p),
                          "vs_E0": gate(dd, y, E0(dd), p)}  # fmt: skip
                if m == "spread":
                    a = dd[y].to_numpy(float)
                    k = a != 0
                    rec[w]["winner_correct_pct"] = float(100 * ((a[k] > 0) == (p[k] > 0)).mean())
            rec["G_line"] = (
                rec["validation"]["vs_line"]["pass"] and rec["holdout_PROVISIONAL"]["vs_line"]["pass"]
            )
            rec["G_engine"] = (
                rec["validation"]["vs_E0"]["pass"] and rec["holdout_PROVISIONAL"]["vs_E0"]["pass"]
            )
            out["candidates"][name] = rec
            print(m, name, {w: round(rec[w]["mae"], 3) for w in ("validation", "holdout_PROVISIONAL")},
                  "line", {w: round(out["line"][w]["mae"], 3) for w in out["line"]}, "G_line", rec["G_line"],
                  "G_engine", rec["G_engine"], flush=True)  # fmt: skip
        if m == "spread":
            a = va[y].to_numpy(float)
            k = a != 0
            out["line_winner_correct_validation_pct"] = float(
                100 * ((a[k] > 0) == (va[L].to_numpy(float)[k] > 0)).mean()
            )
        res["markets"][m] = out
    res["K"] = K
    res["any_beats_line"] = any(
        r["G_line"] for mk in res["markets"].values() for r in mk["candidates"].values()
    )
    res["data_gaps"] = ["dated pre-game injury reports", "lineups / starters announced before tip", "referee crews",
                        "betting-market information other than the line itself (excluded by design here)",
                        "2026-27 roster / transfer data beyond the stored previous-season continuity proxies"]  # fmt: skip
    res["missing_factors_file"] = "outputs/ncaab/missing_factors_261128.json had not appeared; not used"
    c.write_json(OUT, res)
    print("K", K, "any beats line", res["any_beats_line"])
    return 0


def cmd_moneyline(_a: argparse.Namespace) -> int:
    """Moneyline from the best engine-improvement candidate (E2 ridge margin, alpha chosen in discover): P(home win) =
    Phi(pred / s), s fitted on the fit window by win log-loss; compared with the pinned line-implied atlas moneyline."""
    from scipy import optimize

    disc = c.read_json(OUT)
    alpha = disc["markets"]["spread"]["candidates"]["E2_ridge_engines_library"]["param"]
    spec = fmm.load_spec()
    d, eng_cols, lib = frame()
    x = d[np.isfinite(d["actual_margin"]) & np.isfinite(d["line_spread_home"])].reset_index(drop=True)
    x["o"] = np.where(x["actual_margin"] > 0, 1.0, np.where(x["actual_margin"] < 0, 0.0, np.nan))
    x["L"] = x["line_spread_home"].astype(float)
    x["n_min"] = x["n_min_e"].astype(float)
    x["E"] = x[spec["engines"]["cache_names"]["margin"]].astype(
        float
    )  # term_matrix reads it; no term uses it here
    feats = [k for k in eng_cols if k.startswith("m_")] + lib
    ml = spec["components"]["moneyline"]
    out: dict[str, Any] = {"alpha": alpha}
    for w, fit_on, dd in (("validation", x[x["window"] == "train"], x[x["window"] == "validation"]),
                          ("holdout_PROVISIONAL", x[x["window"] != "holdout"], x[x["window"] == "holdout"])):  # fmt: skip
        fit_on, dd = fit_on.reset_index(drop=True), dd.reset_index(drop=True)
        f = fit_ridge(fit_on, feats, "actual_margin", alpha)
        pt, pv = f(fit_on), f(dd)
        o_tr = fit_on["o"].to_numpy(float)
        k = ~np.isnan(o_tr)
        s_ = float(optimize.minimize_scalar(lambda ls, z=pt[k], o_=o_tr[k]: float(c.logloss(c.ncdf(z / np.exp(ls)), o_).sum()),
                                            bounds=(0, 4), method="bounded").x)  # fmt: skip
        p_e2 = c.ncdf(pv / np.exp(s_))
        mu_p, _pt, sd = fmm.location(ml["location_fit"], "spread", dd)
        p_line = c.ncdf((ml["a"] + mu_p) / (ml["kappa"] * sd))
        o = dd["o"].to_numpy(float)
        kk = ~np.isnan(o)
        g = c.boot_day(dd["date"].to_numpy()[kk], c.logloss(p_line[kk], o[kk]) - c.logloss(p_e2[kk], o[kk]))
        out[w] = {"logloss_e2": float(c.logloss(p_e2[kk], o[kk]).mean()), "logloss_line_atlas": float(c.logloss(p_line[kk], o[kk]).mean()),
                  "brier_e2": float(((p_e2[kk] - o[kk]) ** 2).mean()), "brier_line_atlas": float(((p_line[kk] - o[kk]) ** 2).mean()),
                  "winner_correct_e2_pct": float(100 * ((p_e2[kk] > 0.5) == (o[kk] == 1)).mean()),
                  "winner_correct_line_pct": float(100 * ((p_line[kk] > 0.5) == (o[kk] == 1)).mean()),
                  "gain_vs_line": {k2: g[k2] for k2 in ("point", "ci95", "n_days")}, "pass": bool(g["ci95"][0] > 0)}  # fmt: skip
        print(w, out[w], flush=True)
    out["G_line"] = out["validation"]["pass"] and out["holdout_PROVISIONAL"]["pass"]
    c.write_json(c.OUT / "engine2_moneyline.json", out)
    return 0


def cmd_blend(_a: argparse.Namespace) -> int:
    """K = 1 per market: location = line + w x (E2 - line). E2 on the fit window is CROSS-FITTED by season (each
    season predicted by a ridge fitted on the other fit seasons) so w is not fitted on in-sample engine output; w by
    LAD on the fit window; gate = MAE vs the line on VALIDATION (fit train) and HOLDOUT (fit train + validation)."""
    disc = c.read_json(OUT)
    d, eng_cols, lib = frame()
    out: dict[str, Any] = {}
    for m, y, L, pre in (
        ("spread", "actual_margin", "line_spread_home", "m_"),
        ("total", "actual_total", "line_total", "t_"),
    ):
        alpha = disc["markets"][m]["candidates"]["E2_ridge_engines_library"]["param"]
        feats = [k for k in eng_cols if k.startswith(pre)] + lib
        x = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True)
        rec: dict[str, Any] = {"alpha": alpha}
        for w, fit_mask, ev_mask in (("validation", x["window"] == "train", x["window"] == "validation"),
                                     ("holdout_PROVISIONAL", x["window"] != "holdout", x["window"] == "holdout")):  # fmt: skip
            fit_on, dd = x[fit_mask].reset_index(drop=True), x[ev_mask].reset_index(drop=True)
            cross = np.full(len(fit_on), np.nan)
            for s_ in fit_on["season"].unique():
                k = (fit_on["season"] == s_).to_numpy()
                cross[k] = fit_ridge(fit_on[~k], feats, y, alpha)(fit_on[k])
            Lf = fit_on[L].to_numpy(float)
            q0, (wt,) = ft.fit_point(((cross - Lf) / 10.0)[:, None], fit_on[y].to_numpy(float) - Lf)
            e2 = fit_ridge(fit_on, feats, y, alpha)(dd)
            Ld = dd[L].to_numpy(float)
            pred = Ld + q0 + wt * (e2 - Ld) / 10.0
            g = gate(dd, y, Ld, pred)
            rec[w] = {
                "w_per_10pts": wt,
                "q0": q0,
                **metrics(dd, y, pred),
                "line": metrics(dd, y, Ld),
                "vs_line": g,
            }
            print(
                m,
                w,
                round(wt, 3),
                round(q0, 3),
                round(rec[w]["mae"], 4),
                round(rec[w]["line"]["mae"], 4),
                g,
                flush=True,
            )
        rec["G_line"] = rec["validation"]["vs_line"]["pass"] and rec["holdout_PROVISIONAL"]["vs_line"]["pass"]
        out[m] = rec
    c.write_json(c.OUT / "engine2_blend.json", out)
    return 0


COHORT_LIB = (
    c.DATA / "cohort_library_features.parquet"
)  # outcome-free phase-1 library build for the 1,033 rows
# Present but placeholder-valued on every 2026-27 row (constant, outside 99% of the prior range): the 2026-27 build
# fills them without the source data (CBBD roster match share; prior-season player-box presence). Found by an
# outcome-free distribution check after spec 10c1cfd8fb70 was pinned and before any read; that spec is withdrawn.
PLACEHOLDER_2027 = {"n13_matched_share_h", "n13_matched_share_a", "pf_row_home", "pf_row_away"}
ATLAS_BUILT = {"n_h", "n_a", "n_min_e", "neutral", "rest_h", "rest_a", "dso", "month"}  # built by fm_features


def servable_inputs(lib: list[str]) -> tuple[list[str], dict[str, float]]:
    f = pd.read_parquet(COHORT_LIB)
    cov = {k: float(f[k].notna().mean()) for k in lib if k in f}
    keep = [k for k in lib if (k in ATLAS_BUILT or cov.get(k, 0.0) >= 0.9) and k not in PLACEHOLDER_2027]
    return keep, cov


def cmd_servable(_a: argparse.Namespace) -> int:
    """K = 4 alphas per market: ridge on the two PINNED engines (the ones fm_features builds) + every library column
    with >= 90% coverage on the 2026-27 cohort rows; alpha on VALIDATION; gates vs E0 and vs the line."""
    spec = fmm.load_spec()
    d, _eng, lib = frame()
    keep, cov = servable_inputs(lib)
    engines = [spec["engines"]["cache_names"]["total"], spec["engines"]["cache_names"]["margin"]]
    feats = engines + keep
    out: dict[str, Any] = {"inputs": feats, "dropped_for_2027_coverage": sorted(set(lib) - set(keep)),
                           "dropped_placeholder_2027": sorted(PLACEHOLDER_2027),
                           "coverage_2027": cov}  # fmt: skip
    for m, y, L, ecol in (
        ("spread", "actual_margin", "line_spread_home", "margin"),
        ("total", "actual_total", "line_total", "total"),
    ):
        x = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True)
        tr, va, ho = (x[x["window"] == w].reset_index(drop=True) for w in ("train", "validation", "holdout"))
        trva = x[x["window"] != "holdout"].reset_index(drop=True)
        e0 = spec["components"]["total" if m == "total" else "spread"]["engine_only"]
        e0c = spec["engines"]["cache_names"][ecol]

        def E0(dd: pd.DataFrame, e0: dict = e0, e0c: str = e0c) -> np.ndarray:
            return e0["q0"] + e0["q1"] * dd[e0c].to_numpy(float)

        alpha = min(RIDGE_ALPHAS, key=lambda al: metrics(va, y, fit_ridge(tr, feats, y, al)(va))["mae"])
        rec: dict[str, Any] = {"alpha": alpha}
        for w, fit_on, dd in (("validation", tr, va), ("holdout_PROVISIONAL", trva, ho)):
            p = fit_ridge(fit_on, feats, y, alpha)(dd)
            rec[w] = {**metrics(dd, y, p), "line": metrics(dd, y, dd[L].to_numpy(float)), "E0": metrics(dd, y, E0(dd)),
                      "vs_line": gate(dd, y, dd[L].to_numpy(float), p), "vs_E0": gate(dd, y, E0(dd), p)}  # fmt: skip
        rec["G_line"] = rec["validation"]["vs_line"]["pass"] and rec["holdout_PROVISIONAL"]["vs_line"]["pass"]
        rec["G_engine"] = rec["validation"]["vs_E0"]["pass"] and rec["holdout_PROVISIONAL"]["vs_E0"]["pass"]
        out[m] = rec
        print(m, alpha, {w: (round(rec[w]["mae"], 3), round(rec[w]["E0"]["mae"], 3), round(rec[w]["line"]["mae"], 3))
                         for w in ("validation", "holdout_PROVISIONAL")}, "G_line", rec["G_line"], "G_engine", rec["G_engine"])  # fmt: skip
    c.write_json(c.OUT / "engine2_servable.json", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    sub.add_parser("moneyline")
    sub.add_parser("blend")
    sub.add_parser("servable")
    a = p.parse_args(argv)
    return {
        "discover": cmd_discover,
        "moneyline": cmd_moneyline,
        "blend": cmd_blend,
        "servable": cmd_servable,
    }[a.cmd](a)


if __name__ == "__main__":
    _ = ft
    raise SystemExit(main())
