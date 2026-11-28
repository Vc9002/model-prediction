"""Test the missing-factors study's NEW candidates (outputs/ncaab/missing_factors_261128.json, agent a1addffb11736eb87,
read-only) in ncaab-atlas the same way as fm_factors: PRIOR SEASONS ONLY, result-accuracy gates (validation MAE gain,
date-clustered 95% lower bound > 0, fitted on train), then the holdout confirmation.

    python fm_missing.py discover     # -> outputs/ncaab/total_261128/missing_factors_test.json

New relative to fm_factors (the rest of the list was already tested there): altitude, roster turnover, conference
tier mismatch, very early rating (<= 2 games), top-7 player out last game, team-level home-court residual. The
study's "extreme" factor is the served mean itself (a served-model input) and is not used. Places: the line-anchored
location (total, spread) and the improved engine (servable ridge + the factor; gate vs the servable ridge).
"""

from __future__ import annotations

import argparse
from typing import Any

import fm_common as c
import fm_engine2 as e2
import fm_factors as ff
import fm_fit as ft
import fm_model as fmm
import fm_prior as fpr
import numpy as np
import pandas as pd

OUT = c.OUT / "missing_factors_test.json"
SRC = c.REPO / "outputs" / "ncaab" / "missing_factors_261128.json"
NEW = ("f:alt", "f:turnover", "f:tier_hl", "f:early2", "f:top7_out", "f:team_venue")


def columns(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
    x["f:alt"] = (
        (x["n11_elev_diff_a"].astype(float).abs() >= 3000).astype(float).where(x["n11_elev_diff_a"].notna())
    )
    cont = np.minimum(
        x["n8_continuity_same_team_h"].astype(float), x["n8_continuity_same_team_a"].astype(float)
    )
    x["f:turnover"] = (cont <= 0.10).astype(float).where(np.isfinite(cont))
    x["f:tier_hl"] = (x["tier_pair"].astype(str) == "HL").astype(float)
    x["f:early2"] = (x["n_min_e"].astype(float) <= 2).astype(float)
    t7 = x["n7_top7_n_out_prev1_h"].astype(float) + x["n7_top7_n_out_prev1_a"].astype(float)
    x["f:top7_out"] = (t7 > 0).astype(float).where(np.isfinite(t7))
    x["f:team_venue"] = (x["tv_home"].astype(float) - x["tv_away"].astype(float)) / 10.0
    return x


def cmd_discover(_a: argparse.Namespace) -> int:
    if not SRC.exists():
        c.refuse("missing_factors_261128.json not present")
    spec = fmm.load_spec()
    srv = c.read_json(c.OUT / "engine2_servable.json")
    d, _eng, _lib = e2.frame()
    d = columns(d.merge(e2.team_venue(d), on="event_id", how="left"))
    res: dict[str, Any] = {"source": str(SRC.relative_to(c.REPO)), "source_sha256": c.json_sha(SRC), "places": [],
                           "not_used": {"extreme": "the served mean itself (served-model input)"}}  # fmt: skip
    for m, y, L, ecol in (
        ("spread", "actual_margin", "line_spread_home", "margin"),
        ("total", "actual_total", "line_total", "total"),
    ):
        f = d[np.isfinite(d[y]) & np.isfinite(d[L])].reset_index(drop=True).copy()
        f["L"], f["actual"], f["E"] = (
            f[L].astype(float),
            f[y].astype(float),
            f[spec["engines"]["cache_names"][ecol]].astype(float),
        )
        f["n_min"] = f["n_min_e"].astype(float)
        f["o"] = np.where(f["actual"] > f["L"], 1.0, np.where(f["actual"] < f["L"], 0.0, np.nan))
        f["date"] = f["game_date"].astype(str)
        res["places"].append(ff.stepwise("location", m, f, NEW, spec))
        # improved engine + factor (ridge on servable inputs + factor) vs the servable ridge
        steps, accepted = [], []
        for t in NEW:
            ok = np.isfinite(f[t].to_numpy(float))
            tr = f[ok & (f["window"] == "train")].reset_index(drop=True)
            va = f[ok & (f["window"] == "validation")].reset_index(drop=True)
            base = e2.fit_ridge(tr, srv["inputs"] + accepted, y, srv[m]["alpha"])(va)
            cand = e2.fit_ridge(tr, srv["inputs"] + accepted + [t], y, srv[m]["alpha"])(va)
            g = ft.gate_mae(base, cand, va[y].to_numpy(float), va["date"].to_numpy())
            steps.append({"factor": t, "n_validation": len(va), "gain": {k: g.get(k) for k in ("point", "ci95", "n_days")},
                          "accepted": g["pass"]})  # fmt: skip
            if g["pass"]:
                accepted.append(t)
        res["places"].append(
            {"place": "improved_engine", "market": m, "steps": steps, "accepted": accepted, "K": len(NEW)}
        )
        for p in res["places"][-2:]:
            print(m, p["place"], "accepted", p["accepted"], flush=True)
            for s in p["steps"]:
                print(
                    "   ",
                    s["factor"],
                    s["n_validation"],
                    round(s["gain"]["point"], 5),
                    [round(v, 5) for v in s["gain"]["ci95"]],
                )
    res["K"] = sum(p["K"] for p in res["places"])
    res["any_accepted"] = any(p["accepted"] for p in res["places"])
    c.write_json(OUT, res)
    _ = fpr
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    a = p.parse_args(argv)
    return {"discover": cmd_discover}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
