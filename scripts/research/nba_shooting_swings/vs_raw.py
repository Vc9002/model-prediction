"""Tier B deltas against the RAW serving baselines (raw v9 margin, raw v9.2 total mean).

``study.py`` measures every feature model against the train-recalibrated baseline so that
recalibration is not credited as a feature gain. The raw v9 / v9.2 means are what serves, and
on the later windows they are not worse than the recalibrated ones, so this script re-derives the
frozen Tier B predictions (same code path, frozen alphas from frozen.json, train-only fits) and
bootstraps them against the raw means. Nothing is refit with new settings. Run after
``study.py holdout``; it checks that its ridge_all reproduces the stored predictions.

  python scripts/research/nba_shooting_swings/vs_raw.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import OUT
from study import (
    GROUPS,
    Ridge,
    boot_delta,
    build,
    load_harness,
    load_rows,
    margin_metrics,
    per_game,
    split_rows,
    total_metrics,
)


def main() -> None:
    frozen = json.loads((OUT / "frozen.json").read_text())
    stored = {
        "val": json.loads((OUT / "val_results.json").read_text()),
        "hold": json.loads((OUT / "holdout_results.json").read_text()),
    }
    hz = load_harness()
    rows = [r for r in load_rows() if r["event_id"] in hz]
    for r in rows:
        r["h"] = hz[r["event_id"]]
    tr, va, ho, _ = split_rows(rows)
    out: dict = {}
    for target in ("margin", "total"):
        ycol = "y_margin" if target == "margin" else "y_total"
        key = "v9_margin" if target == "margin" else "v92_total"
        fz = frozen[f"B_{target}"]
        y = {n: np.array([r[ycol] for r in s], float) for n, s in (("tr", tr), ("va", va), ("ho", ho))}
        base = {n: np.array([r["h"][key] for r in s], float) for n, s in (("tr", tr), ("va", va), ("ho", ho))}
        a_b = np.polyfit(base["tr"], y["tr"], 1)
        off = {n: a_b[1] + a_b[0] * base[n] for n in base}
        x = {g: {n: build(s, target, (g,)) for n, s in (("tr", tr), ("va", va), ("ho", ho))} for g in GROUPS}
        xall = {n: build(s, target, GROUPS) for n, s in (("tr", tr), ("va", va), ("ho", ho))}
        preds = {}
        for name, mats, alpha in (
            ("ridge_all", xall, fz["ridge_all"]),
            ("add_avail", x["avail"], fz["add_avail"]),
            ("add_shoot", x["shoot"], fz["add_shoot"]),
        ):
            m = Ridge(alpha).fit(mats["tr"], y["tr"] - off["tr"])
            preds[name] = {n: off[n] + m.predict(mats[n]) for n in ("va", "ho")}
        preds["recal"] = {n: off[n] for n in ("va", "ho")}
        for win, nm, split in (("val", "va", va), ("hold", "ho", ho)):
            ref_stored = np.array(stored[win][f"B_{target}"]["_pred"]["ridge_all"])
            if not np.allclose(ref_stored, preds["ridge_all"][nm], atol=1e-8):
                raise SystemExit(f"{target} {win}: reproduced ridge_all differs from the stored predictions")
            dates = np.array([r["date"] for r in split])
            sig_raw = float((y["va"] - base["va"]).std())
            raw_pg = per_game(target, base[nm], y[nm], sig_raw)
            res = {"n": len(split), "raw_mae": float(np.mean(np.abs(y[nm] - base[nm])))}
            res["raw_metrics"] = (
                margin_metrics(base[nm], y[nm], sig_raw)
                if target == "margin"
                else total_metrics(base[nm], y[nm])
            )
            for name, p in preds.items():
                sig = float((y["va"] - (off["va"] if name == "recal" else p["va"])).std())
                pg = per_game(target, p[nm], y[nm], sig)
                res[name] = boot_delta(dates, raw_pg, pg)
                res[name]["mae"] = float(np.mean(np.abs(y[nm] - p[nm])))
            if win == "hold":
                hg = np.array(stored[win][f"B_{target}"]["_pred"]["hgb_all"])
                sig = float((y["va"] - np.array(stored["val"][f"B_{target}"]["_pred"]["hgb_all"])).std())
                res["hgb_all"] = boot_delta(dates, raw_pg, per_game(target, hg, y[nm], sig))
                res["hgb_all"]["mae"] = float(np.mean(np.abs(y[nm] - hg)))
            else:
                hg = np.array(stored[win][f"B_{target}"]["_pred"]["hgb_all"])
                sig = float((y["va"] - hg).std())
                res["hgb_all"] = boot_delta(dates, raw_pg, per_game(target, hg, y[nm], sig))
                res["hgb_all"]["mae"] = float(np.mean(np.abs(y[nm] - hg)))
            out[f"{target}_{win}"] = res
    (OUT / "vs_raw.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"== {k} n={v['n']} raw MAE {v['raw_mae']:.3f}")
        for name in ("recal", "ridge_all", "hgb_all", "add_avail", "add_shoot"):
            d = v[name]["abs"]
            extra = ""
            if "wc" in v[name]:
                w, b = v[name]["wc"], v[name]["brier"]
                extra = (
                    f" winner-correct {w['delta']:+.3f} [{w['lo']:+.3f},{w['hi']:+.3f}]"
                    f" Brier {b['delta']:+.4f} [{b['lo']:+.4f},{b['hi']:+.4f}]"
                )
            print(
                f"  {name:10s} MAE {v[name]['mae']:.3f} dMAE vs raw {d['delta']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]{extra}"
            )


if __name__ == "__main__":
    main()
