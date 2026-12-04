"""NCAAF-7: the frozen pace x points-per-drive total against v7.1 and the v5.2 replay, prior seasons only.

Run from the worktree root: python -B scripts/ncaaf_research/total_261204/ncaaf7.py
"""

from __future__ import annotations

import json
from typing import Any

import lib
import loader as data
import numpy as np
import pandas as pd

v7, v71 = data.v7, data.v71
GATE_N, GATE_GAIN = 1763, 0.02658490602879656


def score(
    df: pd.DataFrame,
    mask: np.ndarray,
    cand: np.ndarray,
    base: np.ndarray,
    p_cand: np.ndarray,
    p_base: np.ndarray,
) -> dict[str, Any]:
    """Candidate against its v7.1 base and the v5.2 replay on the games in ``mask``. Arrays cover the frame."""
    y = df["total"].to_numpy(float)[mask]
    wk = df["wk"].to_numpy()[mask]
    preds = {"v7_pace_ppd": cand[mask], "v71": base[mask], "v52": df["v5_tot"].to_numpy(float)[mask]}
    out: dict[str, Any] = {
        "n": int(mask.sum()),
        "weeks": len(set(wk)),
        "points": {k: lib.point_metrics(y, v, wk) for k, v in preds.items()},
        "gain": {
            f"vs_{k}": {
                "mae": lib.mae_gain(y, preds[k], preds["v7_pace_ppd"], wk),
                "rmse": lib.rmse_gain(y, preds[k], preds["v7_pace_ppd"], wk),
            }
            for k in ("v71", "v52")
        },
        "v71_vs_v52_mae_gain": lib.mae_gain(y, preds["v52"], preds["v71"], wk),
    }
    line = df["close_total"].to_numpy(float)[mask]
    probs = {
        "v7_pace_ppd": p_cand[mask],
        "v71": p_base[mask],
        "v52": df["v52_p_over"].to_numpy(float)[mask],
        "constant_50": np.full(int(mask.sum()), 0.5),
    }
    ok = np.isfinite(line) & (y != line)
    for v in probs.values():
        ok &= np.isfinite(v)
    over = (y[ok] > line[ok]).astype(float)
    block: dict[str, Any] = {"n": int(ok.sum())}
    for metric, fn in (("brier", lib.brier_rows), ("log_loss", lib.logloss_rows)):
        rows = {k: fn(v[ok], over) for k, v in probs.items()}
        block[metric] = {k: round(float(v.mean()), 5) for k, v in rows.items()}
        for k in ("v71", "v52", "constant_50"):
            gain = lib.cluster_boot(rows[k] - rows["v7_pace_ppd"], wk[ok], lambda m: m[:, 0])
            block[f"{metric}_gain_vs_{k}"] = [round(x, 5) for x in gain]
    out["over_at_line"] = block
    return out


def main() -> int:
    df, rows = data.load_games()
    cols = lib.v7_columns(rows)
    y = df["total"].to_numpy(float)
    base = df["v71_tot"].to_numpy(float)
    window = df["window"].to_numpy()
    season = df["season"].to_numpy(int)
    head = lib.head_from_spec(json.loads(data.HEAD_SPEC.read_text(encoding="utf-8"))["total"]["head"])
    adj = head.predict(cols)
    frozen = base + adj
    p_base = df["v71_p_over"].to_numpy(float)
    p_frozen = np.where(
        np.isfinite(p_base),
        lib.shift_prob(np.nan_to_num(p_base, nan=0.5), adj, df["v71_total_sd"].to_numpy(float)),
        np.nan,
    )

    val = window == "validation"
    gate = float((np.abs(y - base) - np.abs(y - frozen))[val].mean())
    if int(val.sum()) != GATE_N or abs(gate - GATE_GAIN) > 1e-6:
        raise SystemExit(f"reproduction gate failed: n {int(val.sum())}, gain {gate}")
    train = window == "train"
    refit = lib.fit_ridge(cols[train], (y - base)[train])
    if np.abs(refit.predict(cols) - adj).max() > 1e-6:
        raise SystemExit("the train-window refit does not reproduce the frozen head")

    hold = window == "holdout"
    result: dict[str, Any] = {
        "reproduction": {"validation_n": int(val.sum()), "validation_gain": gate, "head_refit_matches": True},
        "inputs": data.input_hashes(),
        "primary_holdout_frozen_head": score(df, hold, frozen, base, p_frozen, p_base),
        "validation_frozen_head": score(df, val, frozen, base, p_frozen, p_base),
    }

    # S1: frozen v7.1, head refit per season on all earlier seasons, scored after v7.1's coefficient fit
    s1 = np.full(len(df), np.nan)
    after = df["eastern_date"].astype(str).to_numpy() > "2022-11-11"
    for s in (2022, 2023, 2024, 2025):
        fit = season < s
        te = (season == s) & after
        s1[te] = lib.fit_ridge(cols[fit], (y - base)[fit]).predict(cols[te])
    m1 = np.isfinite(s1)
    a1 = np.nan_to_num(s1)
    p1 = np.where(
        np.isfinite(p_base), lib.shift_prob(np.nan_to_num(p_base, nan=0.5), a1, df["v71_total_sd"]), np.nan
    )
    result["s1_head_expanding"] = score(df, m1, base + a1, base, p1, p_base)
    result["s1_by_season"] = {
        str(s): lib.mae_gain(y[m], base[m], (base + a1)[m], df["wk"].to_numpy()[m])
        for s in (2022, 2023, 2024, 2025)
        for m in [m1 & (season == s)]
    }

    # S2: v7.1 stage 2, total SDs and the head all refit on earlier seasons
    names = tuple(json.loads(data.V71_SPEC.read_text(encoding="utf-8"))["stage2"]["features"])
    wf_base, wf_cand, wf_pb, wf_pc = (np.full(len(df), np.nan) for _ in range(4))
    line = df["close_total"].to_numpy(float)
    for s in range(2019, 2026):
        fit_i, te_i = np.flatnonzero(season < s), np.flatnonzero(season == s)
        fit_rows = [rows[i] for i in fit_i]
        s2 = v71.fit_stage2(fit_rows, names)
        _, t_fit = v7.project(fit_rows, s2)
        _, t_te = v7.project([rows[i] for i in te_i], s2)
        sds = v7.fit_total_sds(t_fit, y[fit_i])
        h = lib.fit_ridge(cols[fit_i], y[fit_i] - t_fit)
        a = h.predict(cols[te_i])
        sd = v7.total_sd_of(t_te, sds)
        pmf = v7.total_pmf(t_te, sd)
        wf_base[te_i], wf_cand[te_i] = t_te, t_te + a
        for k, i in enumerate(te_i):
            if np.isfinite(line[i]):
                up = float(pmf[k, v7.T_GRID > line[i]].sum())
                dn = float(pmf[k, v7.T_GRID < line[i]].sum())
                wf_pb[i] = up / (up + dn)
                wf_pc[i] = float(lib.shift_prob(wf_pb[i], a[k], sd[k]))
    m2 = np.isfinite(wf_cand)
    result["s2_all_refit"] = score(df, m2, wf_cand, wf_base, wf_pc, wf_pb)
    result["s2_by_season"] = {
        str(s): lib.mae_gain(y[m], wf_base[m], wf_cand[m], df["wk"].to_numpy()[m])
        for s in range(2019, 2026)
        for m in [season == s]
    }

    # diagnostics on the holdout
    wk = df["wk"].to_numpy()
    fcs = df["is_fcs"].to_numpy(bool)
    big = np.abs(df["v71_mu"].to_numpy(float)) >= 17
    splits = {
        "season_2024": season == 2024,
        "season_2025": season == 2025,
        "fbs_fbs": ~fcs,
        "fcs_involved": fcs,
        "abs_margin_ge17": big,
        "abs_margin_lt17": ~big,
    }
    result["holdout_splits"] = {
        k: {
            "n": int((hold & m).sum()),
            "mae_gain_vs_v71": lib.mae_gain(y[hold & m], base[hold & m], frozen[hold & m], wk[hold & m]),
            "mean_adj": round(float(adj[hold & m].mean()), 3),
        }
        for k, m in splits.items()
    }
    mu = df["v71_mu"].to_numpy(float)
    controls = {
        "intercept_only": np.zeros((len(df), 0)),
        "v71_margin_only": mu[:, None],
        "sum_column_only": cols[:, 2:3],
        "home_minus_away_only": (cols[:, 0] - cols[:, 1])[:, None],
    }
    result["holdout_controls"] = {}
    for name, x in controls.items():
        c = base + lib.fit_ridge(x[train], (y - base)[train]).predict(x)
        result["holdout_controls"][name] = {
            "mae_gain_vs_v71": lib.mae_gain(y[hold], base[hold], c[hold], wk[hold]),
            "v7_minus_control_mae_gain": lib.mae_gain(y[hold], c[hold], frozen[hold], wk[hold]),
        }
    result["adj_shape"] = {
        "corr_with_v71_margin": round(float(np.corrcoef(adj[hold], mu[hold])[0, 1]), 3),
        "corr_with_sum_column": round(float(np.corrcoef(adj[hold], cols[hold, 2])[0, 1]), 3),
        "mean": round(float(adj[hold].mean()), 3),
        "sd": round(float(adj[hold].std()), 3),
    }
    prim = result["primary_holdout_frozen_head"]
    checks = {
        "mae_gain_vs_v71_lower_bound_above_0": prim["gain"]["vs_v71"]["mae"][1] > 0,
        "over_brier_not_worse_than_v71": prim["over_at_line"]["brier_gain_vs_v71"][0] >= 0,
        "mae_not_worse_than_v52": prim["gain"]["vs_v52"]["mae"][0] >= 0,
    }
    result["support_rule"] = {"checks": checks, "supported": all(checks.values())}
    data.write_json("ncaaf7.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
