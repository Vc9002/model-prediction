"""Outcome-free reproduction gate (quick 261127-ncaab-focus): before any outcome is joined, the one frame builder
(frame.build -> model.predict_frame) must reproduce the frozen daily_261127 inputs for every decision point on game
days <= 2026-11-26 (asks, served p, bc mean, A1, V10, M6), and the history-length PIT probe must show that cutting the
box history at the decision day changes no feature. Writes outputs/ncaab/focus_261127/gate.json and the frame parquet.

    python gate.py
"""

from __future__ import annotations

import sys
from typing import Any

import focus_common as c
import frame
import numpy as np
import pandas as pd

fw, fp = c.fw, c.fp
GATE = c.OUT / "gate.json"
FRAME_PATH = c.DATA / "frame_le_20261126.parquet"
TOL = 1e-6


def compare(mine: pd.DataFrame, ref: pd.DataFrame, cols: dict[str, str]) -> dict[str, Any]:
    j = mine.merge(ref, on="pick_id", how="inner", suffixes=("", "_ref"))
    out: dict[str, Any] = {"ref_rows": len(ref), "matched_rows": len(j)}
    for mc, rc in cols.items():
        a, b = j[mc].astype(float).to_numpy(), j[rc + "_ref" if rc == mc else rc].astype(float).to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        out[mc] = {
            "both_finite": int(both.sum()),
            "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
            "max_abs_diff": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None,
        }
    return out


def main() -> int:
    days = frame.day_list("2026-11-08", c.PROVISIONAL_LAST)
    df = frame.build(days)
    c.DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FRAME_PATH, index=False)
    inp = c.daily.load_inputs(check=True)
    ref = inp[inp["role"] == "point"].copy()
    pts = df[df["role"] == "point"]
    g: dict[str, Any] = {"outcome_free": True, "frame_rows": len(df), "points": len(pts)}
    st_ref = ref[ref["market_type"].isin(["spread", "total"])].rename(columns={"mu_bc": "mu_r"})
    g["spread_total"] = compare(
        pts[pts["market_type"].isin(["spread", "total"])],
        st_ref[["pick_id", "ask_home_over", "ask_away_under", "p_served", "mu_r", "p_v10"]],
        {"ask_home_over": "ask_home_over", "ask_away_under": "ask_away_under", "p_served": "p_served",
         "mu_r": "mu_r", "p_v10": "p_v10"},
    )  # fmt: skip
    tot = pts[pts["market_type"] == "total"]
    g["total_a1"] = compare(tot, st_ref[["pick_id", "p_a1"]], {"p_a1": "p_a1"})
    ml_ref = ref[ref["market_type"] == "moneyline"][["pick_id", "p_served", "p_m6"]]
    g["moneyline"] = compare(
        pts[pts["market_type"] == "moneyline"].rename(columns={"p_r": "p_m6"}),
        ml_ref,
        {"p_served": "p_served", "p_m6": "p_m6"},
    )
    g["points_not_in_ref"] = sorted(set(pts["pick_id"]) - set(ref["pick_id"]))
    g["ref_not_in_points"] = sorted(set(ref["pick_id"]) - set(pts["pick_id"]))
    # served-as-served key counts (legacy: every first-sighting key) vs the frozen inputs' key rows
    keys = df[df["no_call"].isna() & (df["role"].isin(["point", "key"]))]
    g["keys_by_market"] = keys.groupby("market_type").size().to_dict()
    g["ref_keys_by_market"] = (
        inp[(inp["role"] == "key") | ((inp["role"] == "point") & (inp["market_type"] == "moneyline"))]
        .groupby("market_type")
        .size()
        .to_dict()
    )
    # identity substitute for the live logger: ledger neutral_site vs the ESPN schedule flag
    k = df[df["no_call"].isna() & df["ledger_neutral"].notna()]
    g["ledger_vs_espn_neutral"] = {
        "rows": len(k),
        "agree": int((k["ledger_neutral"].astype(bool) == k["neutral"].astype(bool)).sum()),
    }
    # PIT probe: features for points of each decision day rebuilt with the box history stopped at that day
    # PIT probe: the frame cuts the box history at each decision day; rebuild with the full window (<= 11-26) and
    # list every column that moves. The model's ridge columns must not move.
    import model

    probe: dict[str, Any] = {}
    stp = pts[pts["market_type"].isin(["spread", "total"])]
    mcols = set(model.model_columns())
    for day in sorted(set(stp["decision_day"])):
        sub = stp[stp["decision_day"] == day]
        f_long = frame.features(sub, c.PROVISIONAL_LAST).set_index("pick_id")
        f_short = sub.set_index("pick_id")
        cols = [
            x
            for x in f_long.columns
            if x in f_short.columns and f_long[x].dtype.kind in "fb" and x != "rated"
        ]
        d = (f_short[cols].astype(float) - f_long.loc[f_short.index, cols].astype(float)).abs().max()
        moved = {k: float(v) for k, v in d.items() if v > TOL}
        probe[day] = {"points": len(sub), "cols": len(cols), "moved_columns": moved,
                      "model_columns_moved": sorted(set(moved) & mcols)}  # fmt: skip
    g["pit_history_probe"] = probe
    g["no_call_by_market"] = (
        df[df["role"] == "point"].groupby(["market_type", df["no_call_r"].fillna("called")]).size().to_dict()
    )
    g["no_call_by_market"] = {f"{a}:{b}": int(v) for (a, b), v in g["no_call_by_market"].items()}
    fails = []
    for blk in ("spread_total", "total_a1", "moneyline"):
        for k2, v in g[blk].items():
            if isinstance(v, dict) and ((v["max_abs_diff"] or 0) > TOL or v["nan_mismatch"]):
                fails.append(f"{blk}.{k2}")
    if any(v["model_columns_moved"] for v in probe.values()):
        fails.append("pit_history_probe")
    g["frame_parquet_content_sha256"] = c.daily.frame_sha(df)
    g["pass"] = not fails
    g["fails"] = fails
    c.write_json(GATE, g)
    print({k2: v for k2, v in g.items() if k2 not in ("points_not_in_ref", "ref_not_in_points")})
    print("points_not_in_ref", len(g["points_not_in_ref"]), "ref_not_in_points", len(g["ref_not_in_points"]))
    return 0 if g["pass"] else 1


if __name__ == "__main__":
    _ = sys
    raise SystemExit(main())
