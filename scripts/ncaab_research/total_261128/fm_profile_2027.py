"""OUTCOME-FREE profile of ncaab-atlas predictions on the 2026-27 served decision points (no score, result or PnL is
read or joined; the input frame ``focus_261127/full/full_frame.parquet`` was built outcome-free).

It answers one build question on live inputs: does the always-over defect recur? It reports the distribution of
engine-minus-line, of P(over) / P(home covers) / P(home wins), and the share above 50%, by market. It is not a
comparison and not scored.

    .venv\\Scripts\\python scripts\\ncaab_research\\total_261128\\fm_profile_2027.py --allow-2027-history
"""

from __future__ import annotations

import argparse

import fm_common as c
import fm_features as ff
import fm_model as fmm
import numpy as np
import pandas as pd

FRAME = c.REPO / "data" / "research" / "ncaab_market" / "focus_261127" / "full" / "full_frame.parquet"
OUTCOME_COLS = ("actual", "actual_total", "actual_margin", "result", "won", "pnl", "home_score", "away_score")
PROFILE = c.OUT / "profile_2027_outcome_free.json"


def load_points() -> pd.DataFrame:
    df = pd.read_parquet(FRAME)
    bad = [x for x in df.columns if x.lower() in OUTCOME_COLS]
    if bad:
        c.refuse(f"outcome columns in the input frame: {bad}")
    df = df[df["no_call"].isna() & df["cohort"].isin(["total", "spread", "moneyline"])].copy()
    return df.drop_duplicates("pick_id").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--allow-2027-history", action="store_true")
    a = p.parse_args(argv)
    df = load_points()
    rev = df["espn_reversed"].astype("boolean").fillna(False).astype(bool).to_numpy()
    neu = df["espn_neutral"].astype("boolean").fillna(False).astype(bool).to_numpy()
    home = np.where(rev, df["espn_away_team_id"].astype(str), df["espn_home_team_id"].astype(str))
    away = np.where(rev, df["espn_home_team_id"].astype(str), df["espn_away_team_id"].astype(str))
    pts = [{"key": r.pick_id, "decision_utc": r.created_at_utc, "game_day": r.game_day, "home_id": h, "away_id": w,
            "neutral": bool(n)} for r, h, w, n in zip(df.itertuples(), home, away, neu, strict=True)]  # fmt: skip
    f = ff.build_points(pts, fmm.load_spec(), a.allow_2027_history, parity=True).set_index("key")
    # the frame carries phase-1 columns of the same names (n_min, neutral ...): atlas's own PIT inputs win
    df = df.drop(columns=[x for x in f.columns if x in df.columns]).join(f, on="pick_id")
    df["L"] = np.where(df["market_type"] == "moneyline", df["L"], df["line_home"]).astype(float)
    pr = fmm.predict_frame(df, fmm.load_spec())
    df = pd.concat([df, pr.add_prefix("atlas_")], axis=1)
    df.loc[rev & ~neu, "atlas_prob"] = (
        np.nan
    )  # reversed home label on a home floor: venue unknown, fail closed
    out = {"outcome_free": True, "frame": str(FRAME.relative_to(c.REPO)), "engine_parity_max_abs_diff": f.attrs.get(
        "parity_max_abs_diff"), "markets": {}}  # fmt: skip
    for m in ("total", "spread", "moneyline"):
        x = df[df["market_type"] == m]
        pv = x["atlas_prob"].to_numpy(float)
        ok = np.isfinite(pv)
        E = x["E_total" if m == "total" else "E_margin"].to_numpy(float)
        dev = (E - x["L"].to_numpy(float))[ok]
        out["markets"][m] = {
            "points": len(x), "called": int(ok.sum()),
            "no_call": {str(k): int(v) for k, v in x.loc[~ok, "atlas_no_call"].fillna("NO_CALL_OTHER").value_counts().items()},
            "engine_minus_line_mean_sd": [float(np.nanmean(dev)), float(np.nanstd(dev))] if ok.any() else None,
            "p_quantiles_1_5_50_95_99": [float(np.quantile(pv[ok], q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)] if ok.any() else None,
            "share_p_above_half": float((pv[ok] > 0.5).mean()) if ok.any() else None,
            "n_min_lt8_share": float((x["n_min"].to_numpy(float)[ok] < c.EARLY_GAMES).mean()) if ok.any() else None,
        }  # fmt: skip
    c.write_json(PROFILE, out)
    print(PROFILE)
    for m, v in out["markets"].items():
        print(m, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
