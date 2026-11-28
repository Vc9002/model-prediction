"""Extended early-season carry-over grid for NCAAB ratings (quick 261127-daily-ncaab, features workstream).

PRIOR SEASONS ONLY (<= 2025-26, the phase-1 library frame). The inv-ratings discovery (quick
261127-inv-ncaab-ratings-recency) found every best setting at the grid edge toward MORE carry-over (lam0 5 over 2,
rho 0.8 over 0.5, slow Kalman p0 16 q 0.02): the optimum was not bracketed. This stage extends the grid beyond that
edge, reusing the inv-ratings engines and evaluator unchanged, so the optimum is bracketed or the edge is reported.

Same protocol as inv-ratings: fit blend betas on phase-1 TRAIN (< 2023-12-18), compare on VALIDATION
(2023-12-18..2025-02-08) by early-season MAE (min games played < 8); the holdout (>= 2025-02-09) was read in phase 1
and is PROVISIONAL. No 2026-27 row is touched here.

    python scripts/ncaab_research/daily_261127/carryover.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INV = HERE.parent / "inv_ratings_261127"
for _p in (INV, HERE.parent / "forward_261127", HERE.parent / "feature_lab_261127"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import engine as en
import inv

REPO = inv.REPO
OUT = REPO / "outputs" / "ncaab" / "daily_261127"
CACHE = REPO / "data" / "research" / "ncaab_market" / "daily_261127" / "engines_carryover_ext.parquet"
RESULT = OUT / "carryover_discovery.json"

# Pre-declared extension beyond the old edge (lam0 5, rho 0.8, Kalman p0 16 / q 0.02, points lam0 5 / rho 0.8).
# The old edge settings are re-run as anchors so the comparison is within one run.
RIDGE_EXT = [en.RidgeSpec(lam0=l0, rhos=(0.8, 0.9, 1.0)) for l0 in (5.0, 8.0, 12.0, 20.0, 35.0)]
KALMAN_EXT = [
    en.KalmanSpec(p0=p0, q=q, rho=rho) for p0 in (4.0, 9.0, 16.0) for q in (0.005, 0.02) for rho in (0.7, 0.9)
]
POINTS_EXT = [
    en.PointsSpec(lam0=l0, rhos=(0.8, 0.9, 1.0), half_life=30.0, lam_mu=1e9) for l0 in (5.0, 8.0, 12.0, 20.0)
]


def kalman_name(s: en.KalmanSpec) -> str:
    return f"kf_p{s.p0:g}_q{s.q:g}_r{s.rho:g}"


def run() -> pd.DataFrame:
    events = inv.load_prior_events()
    seasons = inv.prior_seasons(events)
    lib = inv.prior_frame()
    queries: dict[int, list[en.Query]] = {}
    for r in lib.itertuples():
        queries.setdefault(int(r.season), []).append(
            en.Query(
                str(r.event_id),
                str(r.game_date),
                str(r.home_team_id),
                str(r.away_team_id),
                0.0 if bool(r.neutral) else 1.0,
            )
        )
    cols: dict[str, dict[str, float]] = {}
    for rs in RIDGE_EXT:
        for rho, d in en.ridge_margin_chain(seasons, queries, rs).items():
            cols[f"m_{inv.ridge_name(rs, rho)}"] = d
        print("ridge", rs, flush=True)
    for ks in KALMAN_EXT:
        cols[f"m_{kalman_name(ks)}"] = en.kalman_margin_chain(seasons, queries, ks)
        print("kalman", ks, flush=True)
    for ps in POINTS_EXT:
        for rho, dp in en.points_chain(seasons, queries, ps).items():
            cols[f"t_{inv.points_name(ps, rho)}"] = {k: v[0] for k, v in dp.items()}
            cols[f"m_{inv.points_name(ps, rho)}"] = {k: v[1] for k, v in dp.items()}
        print("points", ps, flush=True)
    keys = [q.key for qs in queries.values() for q in qs]
    df = pd.DataFrame({"key": keys})
    for c, d in cols.items():
        df[c] = [d.get(k, np.nan) for k in keys]
    nm = inv.n_min_for(seasons, queries)
    df["n_h"] = [nm[k][0] for k in df["key"]]
    df["n_a"] = [nm[k][1] for k in df["key"]]
    inv.lc.assert_outcome_free([c for c in df.columns if c != "key"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CACHE, index=False)
    return df


def bracket(ranked: list[tuple[str, float]], axis_values: dict[str, float]) -> str:
    """'interior' when the best value on an axis is neither its min nor its max."""
    best = ranked[0][0]
    v = axis_values.get(best)
    vals = sorted(set(axis_values.values()))
    if v is None or len(vals) < 3:
        return "n/a"
    return "interior" if vals[0] < v < vals[-1] else ("edge_low" if v == vals[0] else "edge_high")


def main() -> int:
    eng = pd.read_parquet(CACHE) if CACHE.exists() else run()
    lib = inv.prior_frame()
    d = lib.assign(key=lib["event_id"].astype(str)).merge(eng, on="key", how="left")
    d["n_min"] = np.minimum(d["n_h"], d["n_a"])
    d["venue"] = np.where(d["neutral"].astype(bool), 0.0, 1.0)
    eng_cols = [c for c in eng.columns if c.startswith(("m_", "t_"))]
    specs = inv.candidate_specs(eng_cols)
    specs = {m: [s for s in v if not s[1].startswith(("v1_", "v2_", "v3_", "v4_")) and s[1] != "venue"]
             for m, v in specs.items()}  # fmt: skip
    out: dict = {
        "protocol": "prior seasons only; blend betas fit on phase-1 TRAIN, compared on VALIDATION early-season MAE "
        "(min games played < 8); holdout already read in phase 1 -> PROVISIONAL",
        "grid": {
            "ridge": [vars(s) for s in RIDGE_EXT],
            "kalman": [vars(s) for s in KALMAN_EXT],
            "points": [vars(s) for s in POINTS_EXT],
        },
        "K": {m: len(v) for m, v in specs.items()},
    }
    for market in ("spread", "total"):
        res = inv.evaluate_market(d, market, specs[market])
        cands = res["candidates"]
        ranked = sorted(((k, v["validation"]["early_mae"]) for k, v in cands.items()), key=lambda x: x[1])
        lam = {}
        rho = {}
        for k in cands:
            parts = {p[0]: p[1:] for p in k.split(":", 1)[1].split("_")[1:] if p}
            if "l" in parts:
                lam[k] = float(parts["l"])
            if "r" in parts:
                rho[k] = float(parts["r"])
        out[market] = {
            "n_rows": res["n_rows"],
            "top10_validation_early_mae": [
                {
                    "id": k,
                    "early_mae": v,
                    "served_early_mae": cands[k]["validation"]["served_early_mae"],
                    "all_mae": cands[k]["validation"]["mae"],
                    "served_all_mae": cands[k]["validation"]["served_mae"],
                }
                for k, v in ranked[:10]
            ],
            "chosen": res["chosen"],
            "lam0_bracket": bracket(ranked, lam),
            "rho_bracket": bracket(ranked, rho),
        }
    inv.fw.write_json(RESULT, out)
    for m in ("spread", "total"):
        c = out[m]["chosen"]
        print(m, c["id"], "gate", c["gate_passed"], c["validation_early_gain"], out[m]["lam0_bracket"],
              out[m]["rho_bracket"])  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
