"""Freeze ncaab-atlas's improved engine-only component (the 2026-27-servable ridge, ``fm_engine2 servable``) and pin a
NEW spec at a new path. The line-anchored components are unchanged (copied from spec f8e672e28ce1, which stays on
disk byte-identical so the earlier pins and guards keep verifying). PRIOR SEASONS ONLY.

    python fm_engine_freeze.py freeze     # fit + moneyline gate + SD -> outputs/ncaab/total_261128/engine_freeze.json
    python fm_engine_freeze.py pin        # spec_atlas_engine_261128.json + LF content-sha stamp
    python fm_engine_freeze.py verify-pin

Fitted on every <= 2025-26 row: ridge (alpha from validation) on the two pinned engines + the servable library columns,
NaN -> fit-window median, standardised. SD: heteroscedastic exp(Z g) on CROSS-FITTED (leave-one-season-out)
residuals. Moneyline: P(home win) = Phi((a + mean) / (k s)), a and k by win log-loss on cross-fitted means; it replaces
the pinned engine-only moneyline only if its VALIDATION and HOLDOUT win log-loss beat it (95% LB > 0).
"""

from __future__ import annotations

import argparse
from typing import Any

import fm_common as c
import fm_engine2 as e2
import fm_fit as ft
import fm_model as fmm
import numpy as np
import pandas as pd

FREEZE = c.OUT / "engine_freeze.json"
SPEC2 = c.HERE / "spec_atlas_engine_261128.json"
SPEC2_STAMP = c.HERE / "spec_atlas_engine_261128.sha256"


def ridge_params(tr: pd.DataFrame, cols: list[str], y: str, alpha: float) -> dict[str, Any]:
    from sklearn.linear_model import Ridge

    X = tr[cols].to_numpy(float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    r = Ridge(alpha=alpha).fit((X - mu) / sd, tr[y].to_numpy(float))
    return {"cols": cols, "median": med.tolist(), "mean": mu.tolist(), "scale": sd.tolist(),
            "coef": r.coef_.tolist(), "intercept": float(r.intercept_), "alpha": alpha}  # fmt: skip


def ridge_predict(p: dict[str, Any], d: pd.DataFrame) -> np.ndarray:
    X = d[p["cols"]].to_numpy(float)
    X = np.where(np.isnan(X), np.asarray(p["median"]), X)
    return ((X - np.asarray(p["mean"])) / np.asarray(p["scale"])) @ np.asarray(p["coef"]) + p["intercept"]


def cross_fit(x: pd.DataFrame, cols: list[str], y: str, alpha: float) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for s in x["season"].unique():
        k = (x["season"] == s).to_numpy()
        out[k] = ridge_predict(ridge_params(x[~k], cols, y, alpha), x[k])
    return out


def sd_Z(d: pd.DataFrame, mean: np.ndarray, market: str) -> np.ndarray:
    return fmm.sd_matrix(market, d.assign(L=mean, n_min=d["n_min_e"].astype(float)))


def fit_ml(mean: np.ndarray, s: np.ndarray, o: np.ndarray) -> dict[str, float]:
    from scipy import optimize

    k = ~np.isnan(o)

    def nll(th: np.ndarray) -> float:
        return float(c.logloss(c.ncdf((th[0] + mean[k]) / (np.exp(th[1]) * s[k])), o[k]).sum())

    th = optimize.minimize(nll, np.zeros(2), method="L-BFGS-B").x
    return {"a": float(th[0]), "kappa": float(np.exp(th[1]))}


def cmd_freeze(_a: argparse.Namespace) -> int:
    spec = fmm.load_spec()
    srv = c.read_json(c.OUT / "engine2_servable.json")
    d, _eng, _lib = e2.frame()
    out: dict[str, Any] = {"inputs": srv["inputs"], "markets": {}}
    for m, y, L in (("spread", "actual_margin", "line_spread_home"), ("total", "actual_total", "line_total")):
        x = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True)
        alpha = srv[m]["alpha"]
        cf = cross_fit(x, srv["inputs"], y, alpha)
        g = ft.fit_sd(x[y].to_numpy(float) - cf, sd_Z(x, cf, m))
        s = np.exp(np.clip(sd_Z(x, cf, m) @ np.asarray(g), -5, 5))
        z = (x[y].to_numpy(float) - cf) / s
        rec: dict[str, Any] = {"ridge": ridge_params(x, srv["inputs"], y, alpha), "sd_gamma": g,
                               "sd_calibration_cross_fitted": {"z_sd": float(z.std()), "within_1sd": float((np.abs(z) < 1).mean()),
                                                               "within_2sd": float((np.abs(z) < 2).mean())}}  # fmt: skip
        if m == "spread":
            o = np.where(x[y] > 0, 1.0, np.where(x[y] < 0, 0.0, np.nan))
            gates = {}
            for w, fit_mask, ev_mask in (("validation", x["window"] == "train", x["window"] == "validation"),
                                         ("holdout_PROVISIONAL", x["window"] != "holdout", x["window"] == "holdout")):  # fmt: skip
                fo, ev = x[fit_mask].reset_index(drop=True), x[ev_mask].reset_index(drop=True)
                cfo = cross_fit(fo, srv["inputs"], y, alpha)
                go = ft.fit_sd(fo[y].to_numpy(float) - cfo, sd_Z(fo, cfo, m))
                so = np.exp(np.clip(sd_Z(fo, cfo, m) @ np.asarray(go), -5, 5))
                oo = np.where(fo[y] > 0, 1.0, np.where(fo[y] < 0, 0.0, np.nan))
                mlp = fit_ml(cfo, so, oo)
                me = ridge_predict(ridge_params(fo, srv["inputs"], y, alpha), ev)
                se = np.exp(np.clip(sd_Z(ev, me, m) @ np.asarray(go), -5, 5))
                p_new = c.ncdf((mlp["a"] + me) / (mlp["kappa"] * se))
                eo = spec["components"]["moneyline"]["engine_only"]
                ev2 = ev.assign(
                    E=ev[spec["engines"]["cache_names"]["margin"]].astype(float),
                    n_min=ev["n_min_e"].astype(float),
                )
                mo, so_ = fmm.engine_only(eo, ev2, "spread")
                p_old = c.ncdf((eo["a"] + mo) / so_)
                oe = np.where(ev[y] > 0, 1.0, np.where(ev[y] < 0, 0.0, np.nan))
                k = ~np.isnan(oe)
                b = c.boot_day(
                    ev["date"].to_numpy()[k], c.logloss(p_old[k], oe[k]) - c.logloss(p_new[k], oe[k])
                )
                gates[w] = {"logloss_new": float(c.logloss(p_new[k], oe[k]).mean()), "logloss_pinned_engine_only": float(c.logloss(p_old[k], oe[k]).mean()),
                            "gain": {kk: b[kk] for kk in ("point", "ci95", "n_days")}, "pass": bool(b["ci95"][0] > 0)}  # fmt: skip
                print("ml", w, gates[w], flush=True)
            rec["moneyline_gate"] = gates
            rec["moneyline_adopted"] = all(v["pass"] for v in gates.values())
            rec["moneyline"] = fit_ml(cf, s, o)
        out["markets"][m] = rec
        print(m, "alpha", alpha, rec["sd_calibration_cross_fitted"], flush=True)
    c.write_json(FREEZE, out)
    return 0


def build_spec2() -> dict[str, Any]:
    old = fmm.load_spec()
    fz = c.read_json(FREEZE)
    srv = c.read_json(c.OUT / "engine2_servable.json")
    new = dict(old)
    new["withdrawn_before_read"] = {"spec_sha256": "10c1cfd8fb70317c10807aa024076ce69e13d0911232f6877aae2d3a1f638eec",
                                    "why": "4 inputs are placeholder-valued on every 2026-27 row (n13_matched_share_h/a = 0, "
                                           "pf_row_home/away = 0); found by an outcome-free check; never read"}  # fmt: skip
    new["supersedes"] = {"spec_sha256": c.json_sha(fmm.SPEC_PATH), "path": "scripts/ncaab_research/total_261128/spec_full_261128.json",
                         "what_changed": "engine-only components (used when a game has no line, and for the engine-only "
                                         "arm) replaced by the servable ridge engine; every line-anchored component unchanged"}  # fmt: skip
    new["engine_only_ridge"] = {
        "inputs": fz["inputs"], "fit_window": "every <= 2025-26 phase-1 library row",
        "gates": {m: {"G_engine_vs_pinned_engine_only": srv[m]["G_engine"], "G_line": srv[m]["G_line"],
                      "validation_mae": srv[m]["validation"]["mae"], "holdout_mae": srv[m]["holdout_PROVISIONAL"]["mae"],
                      "line_validation_mae": srv[m]["validation"]["line"]["mae"],
                      "line_holdout_mae": srv[m]["holdout_PROVISIONAL"]["line"]["mae"]} for m in ("spread", "total")},
        "total": {"ridge": fz["markets"]["total"]["ridge"], "sd_gamma": fz["markets"]["total"]["sd_gamma"]},
        "spread": {"ridge": fz["markets"]["spread"]["ridge"], "sd_gamma": fz["markets"]["spread"]["sd_gamma"]},
        "moneyline": {"adopted": fz["markets"]["spread"]["moneyline_adopted"], **fz["markets"]["spread"]["moneyline"]},
        "input_names_2027": {"t_pt_l5_r0.8_h30": "E_total", "m_kf_p16_q0.02": "E_margin", "n_min_e": "n_min"},
    }  # fmt: skip
    return new


def cmd_pin(_a: argparse.Namespace) -> int:
    c.write_json(SPEC2, build_spec2())
    sha = c.json_sha(SPEC2)
    SPEC2_STAMP.write_text(f"{sha}  spec_atlas_engine_261128.json\n", encoding="utf-8", newline="\n")
    print(sha)
    return 0


def load_spec2(check: bool = True) -> dict[str, Any]:
    if check and c.json_sha(SPEC2) != SPEC2_STAMP.read_text(encoding="utf-8").split()[0]:
        c.refuse("engine spec differs from its sha256 stamp")
    return c.read_json(SPEC2)


def engine_ridge_predict(
    spec2: dict[str, Any], market: str, d: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """2026-27 rows: (mean, sd) of the improved engine-only component. ``d`` carries the library columns plus
    E_total / E_margin / n_min / n_h / n_a / rest / dso / month / neutral (renamed to the fit names here)."""
    er = spec2["engine_only_ridge"]
    x = d.copy()
    for fit_name, name in er["input_names_2027"].items():
        x[fit_name] = x[name]
    comp = er["total" if market == "total" else "spread"]
    mean = ridge_predict(comp["ridge"], x)
    s = np.exp(
        np.clip(
            sd_Z(x, mean, "total" if market == "total" else "spread") @ np.asarray(comp["sd_gamma"]), -5, 5
        )
    )
    return mean, s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("freeze", "pin", "verify-pin"):
        sub.add_parser(n)
    a = p.parse_args(argv)
    if a.cmd == "verify-pin":
        load_spec2()
        print("ok", c.json_sha(SPEC2))
        return 0
    return {"freeze": cmd_freeze, "pin": cmd_pin}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
