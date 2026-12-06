"""Derived reporting numbers from results.json / dev_results.json / plumbing_fabricated.json -> summary.json.

No data access beyond the committed JSON: feature ablation table, P(positive day) implied by bets a day and hit
rate, days needed to show a given daily edge, and the selection-bias (deflation) comparison.
"""

from __future__ import annotations

import json
from typing import Any

import common as c
import numpy as np

OUT = c.OUT


def main() -> int:
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    dev = json.loads((OUT / "dev_results.json").read_text(encoding="utf-8"))
    fab = json.loads((OUT / "plumbing_fabricated.json").read_text(encoding="utf-8"))
    acc = r["accuracy"]
    fits = {f["id"]: f for f in r["feature_fits"]}
    rows = []
    for fid, f in fits.items():
        m = f["market"]
        ref = "v9" if m == "spread" else "served"
        rid = f"{m}|{fid}|t0.00|any|all"
        a_all, a_test = acc["all"][m].get(fid, {}), acc["test"][m].get(fid, {})
        line_mae = acc["all"][m]["line itself"]["mae"]
        imp = a_all.get(f"mae_improvement_vs_{ref}") or {}
        gt = r["grid_test"].get(rid, {})
        gd = dev["grid_dev"].get(rid, {})
        rows.append(
            {
                "id": fid,
                "market": m,
                "family": f["family"],
                "target": "line + correction (b)" if f["target"] == "b" else "own margin / total (a)",
                "phase1_validation_point": f["validation_point_phase1"],
                "phase1_metric": f["phase1_primary"],
                "mae_all": a_all.get("mae"),
                "mae_minus_line_all": None if a_all.get("mae") is None else a_all["mae"] - line_mae,
                "mae_improvement_vs_served_all": imp.get("point"),
                "mae_improvement_vs_served_all_ci95": [imp.get("lo95"), imp.get("hi95")],
                "mae_improvement_vs_served_test": (a_test.get(f"mae_improvement_vs_{ref}") or {}).get(
                    "point"
                ),
                "brier_all": a_all.get("brier"),
                "dev_units": gd.get("units_per_slate_day", 0.0) * 11 if gd else None,
                "dev_bets": gd.get("bets"),
                "test_units": gt.get("test_units_per_day", 0.0) * 7 if gt else None,
                "test_bets": (gt.get("test_flat") or {}).get("bets"),
                "pit_unverified": f["pit_unverified"],
            }
        )
    rows.sort(key=lambda x: (x["market"], -(x["mae_improvement_vs_served_all"] or -99)))
    named = r["named"]
    implied = {}
    for name in ("P-best", "P-portfolio", "P-spread", "S-all-one-per-game", "walk-forward"):
        t = named[name]["all"]
        s = t["flat"]
        if not s.get("active_days"):
            continue
        n = round(s["bets_per_day"])
        implied[name] = {
            "bets_per_day": s["bets_per_day"],
            "hit_rate_all_days": s["hit_rate"],
            "mean_cost": t["mean_cost"],
            "p_positive_day_at_observed_hit": c.p_positive_day(n, s["hit_rate"], t["mean_cost"]),
            "p_positive_day_at_break_even_hit": c.p_positive_day(n, t["mean_cost"], t["mean_cost"]),
            "observed_pct_positive_days": s["pct_pos_days"],
            "sd_day": s["sd_day"],
            "days_needed_for": {str(e): c.days_needed(s["sd_day"], e) for e in (0.25, 0.5, 1.0, 2.0)},
        }
    null_dev = [x for x in fab["dev"]["selected_rule_dev_units_per_day_under_null"] if x is not None]
    p_best_dev = dev["grid_dev"][r["selection"]["P-best"]]["units_per_slate_day"]
    deflation = {
        "p_best_dev_units_per_slate_day": p_best_dev,
        "null_best_of_grid_mean": float(np.mean(null_dev)),
        "null_best_of_grid_p90": float(np.percentile(null_dev, 90)),
        "share_of_null_maxima_at_or_above_p_best": float(np.mean(np.asarray(null_dev) >= p_best_dev)),
        "K": 165,
        "bonferroni_alpha": 0.05 / 165,
    }
    grid_test = r["grid_test"]
    test_pos = sum(1 for v in grid_test.values() if (v["test_flat"].get("units") or 0) > 0)
    dev_rank = sorted(grid_test, key=lambda k: -grid_test[k]["dev_units_per_day"])
    corr = float(
        np.corrcoef(
            [grid_test[k]["dev_units_per_day"] for k in dev_rank],
            [grid_test[k]["test_units_per_day"] for k in dev_rank],
        )[0, 1]
    )
    payload: dict[str, Any] = {
        "feature_table": rows,
        "implied_daily": implied,
        "deflation": deflation,
        "grid_dev_vs_test": {
            "rules": len(grid_test),
            "test_positive": test_pos,
            "corr_dev_test_units_per_day": corr,
        },
        "p_best_series": {
            "flat": named["P-best"]["dev"]["series_flat"] + named["P-best"]["test"]["series_flat"],
            "edge_scaled": named["P-best"]["dev"]["series_es"] + named["P-best"]["test"]["series_es"],
        },
        "walk_forward_picks": r["walk_forward_picks"],
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("implied_daily", "deflation", "grid_dev_vs_test")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
