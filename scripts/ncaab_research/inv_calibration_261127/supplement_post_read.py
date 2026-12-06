"""POST-READ supplement to the calibration investigation (labelled; prior seasons <= 2025-26 only, no 2026-27 outcome).

Written after the one logged 2026-27 read, to answer review questions. It changes no pinned artifact, refits nothing
that was pinned, and reads no 2026-27 outcome:
  (a) moneyline: does the spread-line blend (M5/M6/M7) beat the LINE-ONLY probability (served margin weight 0)?
  (b) the history served_p_home_ml_export column vs the t8 stand-in used in discovery
  (c) heteroscedastic SD with the brief's games-played and pace covariates (n_min, tempo total), spread/total
  (d) outcome-free: ties in the PIT spread line pick for moneyline rows (equal timestamps, different lines)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib as cb

OUT = cb.OUT / "supplement_post_read.json"


def _diff(d: pd.DataFrame, p_ref: np.ndarray, p_new: np.ndarray) -> dict[str, Any]:
    o = d["o"].to_numpy(float)
    ok = ~np.isnan(o) & ~np.isnan(p_ref) & ~np.isnan(p_new)
    dates = d["date"].to_numpy()[ok]
    return {
        "n": int(ok.sum()),
        "brier_ref": float(cb.brier(p_ref, o)[ok].mean()),
        "brier_new": float(cb.brier(p_new, o)[ok].mean()),
        "d_brier": cb.clustered(dates, (cb.brier(p_ref, o) - cb.brier(p_new, o))[ok]),
        "d_logloss": cb.clustered(dates, (cb.logloss(p_ref, o) - cb.logloss(p_new, o))[ok]),
    }


def moneyline_vs_line_only(joined: pd.DataFrame) -> dict[str, Any]:
    H = cb.history_frame(joined, "moneyline")
    H["p_export"] = joined.set_index("event_id").loc[H["event_id"], "served_p_home_ml_export"].to_numpy(float)
    tr = H[H["window"] == "train"].reset_index(drop=True)
    specs = {s.sid: s for s in cb.spec_list("moneyline")}
    fair = cb.ml_fair_fit(tr)
    out: dict[str, Any] = {"line_only_fit_train": fair}
    for w in ("validation", "holdout"):
        d = H[H["window"] == w].reset_index(drop=True)
        p_line = cb.ml_fair(fair, d)
        rec: dict[str, Any] = {}
        for sid in ("M5_line", "M6_line_hetero", "M7_logit_mu_line"):
            p, _ = cb.predict_spec(specs[sid], cb.fit_spec(specs[sid], tr), d)
            rec[f"{sid}_vs_line_only"] = _diff(d, p_line, p)
        rec["served_t8_vs_line_only"] = _diff(d, p_line, d["p_served"].to_numpy(float))
        rec["served_export_vs_t8_standin"] = _diff(
            d, d["p_served"].to_numpy(float), d["p_export"].to_numpy(float)
        )
        p6, _ = cb.predict_spec(specs["M6_line_hetero"], cb.fit_spec(specs["M6_line_hetero"], tr), d)
        rec["M6_vs_served_export"] = _diff(d, d["p_export"].to_numpy(float), p6)
        out[w] = rec
    return out


def hetero_extra(joined: pd.DataFrame) -> dict[str, Any]:
    """C6 with n_min (games played, min of the two teams) and the tempo total (pace) added to the log-SD."""
    out: dict[str, Any] = {}
    j = joined.set_index("event_id")
    for market in ("spread", "total"):
        H = cb.history_frame(joined, market)
        nmin = j.loc[H["event_id"], "n_min"].to_numpy(float)
        pace = j.loc[H["event_id"], "v6t_mean_total"].to_numpy(float)
        pace = np.where(np.isnan(pace), np.nanmean(pace), pace)
        extra = np.column_stack([np.log1p(nmin) - 2.5, (pace - 143.0) / 10.0])
        tr_m = (H["window"] == "train").to_numpy()
        base = {s.sid: s for s in cb.spec_list(market)}["C6_line_hetero"]

        def design(
            d: pd.DataFrame, ex: np.ndarray, base: cb.Spec = base
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            y, X, Z = cb._design(base, d)
            return y, X, np.column_stack([Z, ex])

        y, X, Z = design(H[tr_m], extra[tr_m])
        keep = cb._trim(y)
        y, X, Z = y[keep], X[keep], Z[keep]
        beta0 = np.linalg.lstsq(X, y, rcond=None)[0]
        g0 = np.zeros(Z.shape[1])
        g0[0] = np.log((y - X @ beta0).std())
        from scipy import optimize

        r = optimize.minimize(cb._nll, np.concatenate([beta0, g0]), args=(y, X, Z, False), method="L-BFGS-B")
        th, kx = r.x, X.shape[1]
        c6_fit = cb.fit_spec(base, H[tr_m].reset_index(drop=True))
        rec: dict[str, Any] = {"theta": th.tolist(), "sd_terms": ["const", "size", "early", "neutral", "ldso",
                                                                   "log1p(n_min)", "pace"]}  # fmt: skip
        for w in ("validation", "holdout"):
            m = (H["window"] == w).to_numpy()
            d = H[m].reset_index(drop=True)
            _, Xv, Zv = design(d.assign(actual=0.0), extra[m])
            s = np.exp(np.clip(Zv @ th[kx:], -5, 5))
            point = d["L"].to_numpy(float) + Xv @ th[:kx]
            p_new = cb.ev.p_above_line(point, s, d["L"].to_numpy(float), np.full(len(d), "normal"))
            p_c6, _ = cb.predict_spec(base, c6_fit, d)
            rec[w] = {
                "vs_C6": _diff(d, p_c6, p_new),
                "vs_served": _diff(d, d["p_served"].to_numpy(float), p_new),
            }
        out[market] = rec
    return out


def pit_line_ties(ledger_db: Path) -> dict[str, Any]:
    rows, _ = cb.fw.load_ledger_rows(ledger_db)
    lines = cb.pit_spread_lines(rows)
    coh = [r for r in cb.fw.read_jsonl(cb.COHORT) if r["market_type"] == "moneyline"]
    n, ties, spread_pts = 0, 0, []
    for r in coh:
        t = cb.fw.parse_utc(r["created_at_utc"])
        c = [
            (cb.fw.parse_utc(ts), lh)
            for ts, lh in lines.get(str(r["event_id"]), [])
            if cb.fw.parse_utc(ts) <= t
        ]
        if not c:
            continue
        n += 1
        latest = max(x[0] for x in c)
        vals = {lh for ts, lh in c if ts == latest}
        if len(vals) > 1:
            ties += 1
            spread_pts.append(max(vals) - min(vals))
    return {"outcome_free": True, "moneyline_rows_with_pit_line": n, "rows_with_tied_latest_timestamp_lines": ties,
            "tie_line_gaps_points": spread_pts}  # fmt: skip


def main() -> int:
    _rule, joined = cb.fw.phase1_joined()
    res = {
        "label": "POST-READ supplement: prior seasons <= 2025-26 only, no 2026-27 outcome read; descriptive",
        "moneyline_vs_line_only": moneyline_vs_line_only(joined),
        "hetero_with_games_played_and_pace": hetero_extra(joined),
        "pit_line_ties": pit_line_ties(Path(cb.fw.DEFAULT_LEDGER)),
    }
    cb.fw.write_json(OUT, cb.ev._jsonable(res))
    print(json.dumps(cb.ev._jsonable(res), indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
