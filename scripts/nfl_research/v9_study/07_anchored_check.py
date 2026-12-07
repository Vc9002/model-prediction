"""Market-anchored form of the 06 structural models, walk-forward, seasons 2024 and earlier only.

Served form: anchored = line + k * (model - line). For evaluation season s, k is the
least-squares slope (no intercept) of (actual - line) on (model - line) over the earlier
seasons' out-of-fold walk-forward predictions, 2018..s-1 (2017 is excluded because its model
saw a single training season). The probability sigma is the root-mean-square residual of the
anchored mean on those same earlier seasons. Nothing is tuned on the evaluation season.

Models (fixed by the 06 study, no re-selection here):
- TOTAL: Joint Ridge, no weather columns, plus the live-style dome flag (06 "live-style dome").
- MARGIN: Joint Ridge Full (06 margin set, no is_home_modern).

Locked holdout: 2025-2026 games are never loaded; the 06 builders assert this. The incumbent
(v7.1 / v7.2) per-game predictions do not exist in the repo harness outputs, so incumbents are
quoted from aggregates only (see the output for what is available and why it is not paired).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from model_prediction.calibration import calibration_metrics

DATA_DIR = REPO / "outputs" / "nfl_research" / "v9_study"
REPLAY_JSON = REPO / "outputs" / "nfl" / "nfl_v7_replay.json"
V71_JSON = REPO / "outputs" / "nfl" / "nfl_v71_shrink.json"

FIT_FIRST_SEASON = 2018
WINDOWS = {"2021-2024": 2021, "2019-2024": 2019}
EPS = 1e-6


def _load_06() -> Any:
    spec = importlib.util.spec_from_file_location("v9_06", HERE / "06_clean_ablation.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def anchored_rows(
    line: np.ndarray, model: np.ndarray, actual: np.ndarray, seasons: np.ndarray, first_eval: int
) -> dict[str, np.ndarray]:
    """Per-row anchored mean and sigma for evaluation seasons >= first_eval; k, sigma from earlier seasons."""
    mu = np.full(len(line), np.nan)
    sigma = np.full(len(line), np.nan)
    k_by_season: dict[int, float] = {}
    sig_by_season: dict[int, float] = {}
    for s in range(first_eval, 2025):
        fit = (seasons >= FIT_FIRST_SEASON) & (seasons < s)
        assert fit.any(), f"no fit seasons before {s}"
        x = model[fit] - line[fit]
        y = actual[fit] - line[fit]
        k = float(np.sum(x * y) / np.sum(x * x))
        resid = y - k * x
        sig = float(np.sqrt(np.mean(resid**2)))
        te = seasons == s
        mu[te] = line[te] + k * (model[te] - line[te])
        sigma[te] = sig
        k_by_season[s] = k
        sig_by_season[s] = sig
    ev = seasons >= first_eval
    return {"mu": mu[ev], "sigma": sigma[ev], "k": k_by_season, "sig": sig_by_season, "mask": ev}


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def logistic_slope(z: np.ndarray, y: np.ndarray) -> float:
    """Slope of a 2-parameter logistic fit y ~ a + b*z (Newton, no penalty)."""
    a, b = 0.0, 1.0
    for _ in range(30):
        eta = a + b * z
        p = 1 / (1 + np.exp(-eta))
        g = np.array([np.sum(y - p), np.sum((y - p) * z)])
        w = p * (1 - p)
        h = np.array([[np.sum(w), np.sum(w * z)], [np.sum(w * z), np.sum(w * z * z)]])
        try:
            step = np.linalg.solve(h + 1e-9 * np.eye(2), g)
        except np.linalg.LinAlgError:
            return float("nan")
        a, b = a + step[0], b + step[1]
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(b)


def slope_ci(z: np.ndarray, y: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    vals = np.array([logistic_slope(z[i], y[i]) for i in idx])
    vals = vals[np.isfinite(vals)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_market(
    m06: Any,
    name: str,
    line: np.ndarray,
    model: np.ndarray,
    actual: np.ndarray,
    seasons: np.ndarray,
    first_eval: int,
) -> dict[str, Any]:
    a = anchored_rows(line, model, actual, seasons, first_eval)
    ev = a["mask"]
    ln, md, ac, se, mu, sg = line[ev], model[ev], actual[ev], seasons[ev], a["mu"], a["sigma"]
    n = len(ln)
    assert not np.isnan(mu).any()
    idx = m06.make_boot_idx(n)

    loss_a = np.abs(ac - mu)
    loss_l = np.abs(ac - ln)
    mae = {
        "n": n,
        "anchored_mae": float(loss_a.mean()),
        "line_mae": float(loss_l.mean()),
        "model_alone_mae": float(np.abs(ac - md).mean()),
        "anchored_bias": float((mu - ac).mean()),
        "line_bias": float((ln - ac).mean()),
        "model_alone_bias": float((md - ac).mean()),
        "anchored_rmse": float(np.sqrt(np.mean((ac - mu) ** 2))),
        "line_rmse": float(np.sqrt(np.mean((ac - ln) ** 2))),
        "vs_line": m06.paired_compare(loss_a, loss_l, se, idx),
        "k_by_season": {int(s): round(v, 4) for s, v in a["k"].items()},
        "sigma_by_season": {int(s): round(v, 3) for s, v in a["sig"].items()},
        "per_season_mae": {
            int(s): {
                "n": int((se == s).sum()),
                "anchored": float(loss_a[se == s].mean()),
                "line": float(loss_l[se == s].mean()),
            }
            for s in sorted(set(se.tolist()))
        },
    }

    # Cover / over probability, pushes excluded (same event definition as the incumbents).
    np_mask = ac != ln
    y = (ac[np_mask] > ln[np_mask]).astype(float)
    p = np.clip(norm.cdf((mu[np_mask] - ln[np_mask]) / sg[np_mask]), EPS, 1 - EPS)
    se_np = se[np_mask]
    nn = len(y)
    idx_np = m06.make_boot_idx(nn)
    br_a = (p - y) ** 2
    br_b = np.full(nn, 0.25)
    ll_a = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll_b = np.full(nn, np.log(2.0))
    cm = calibration_metrics(p.tolist(), y.astype(int).tolist())
    z = _logit(p)
    slope_own = logistic_slope(z, y)
    lo, hi = slope_ci(z, y, idx_np)
    prob = {
        "n_non_push": nn,
        "n_push": int(n - nn),
        "outcome_rate": float(y.mean()),
        "anchored_brier": float(br_a.mean()),
        "baseline50_brier": 0.25,
        "anchored_log_loss": float(ll_a.mean()),
        "baseline50_log_loss": float(np.log(2.0)),
        "brier_vs_50": m06.paired_compare(br_a, br_b, se_np, idx_np),
        "log_loss_vs_50": m06.paired_compare(ll_a, ll_b, se_np, idx_np),
        "calibration_slope": slope_own,
        "calibration_slope_ci": [lo, hi],
        "calibration_slope_repo_metric": float(cm["calibration_slope"]),
        "mean_abs_distance_from_50": float(np.mean(np.abs(p - 0.5))),
        "side_correct": float(np.mean((p >= 0.5) == (y == 1))),
        "per_season": {
            int(s): {
                "n": int((se_np == s).sum()),
                "brier": float(br_a[se_np == s].mean()),
                "log_loss": float(ll_a[se_np == s].mean()),
            }
            for s in sorted(set(se_np.tolist()))
        },
    }
    return {"market": name, "mae": mae, "prob": prob}


def incumbent_aggregates() -> dict[str, Any]:
    """Aggregates from the repo harness outputs, 2021-2024 sections only.

    Per-game predictions are not stored in those files (only per-season/per-window
    aggregates and 2026 ledger rows, which are not read). Values are raw v7 engine numbers
    (spread: v7 = v7.1 unshrunk; total: variant B with recorded observed weather, raw) for the
    per-season rows; the 'train' window rows (2021-09-09..2024-09-26) come from the 11-23 shrink fits.
    """
    rp = json.loads(REPLAY_JSON.read_text(encoding="utf-8"))
    sh = json.loads(V71_JSON.read_text(encoding="utf-8"))
    keep = ("n", "brier", "log_loss", "calibration_slope", "hit_rate_favoured_side")
    out: dict[str, Any] = {"per_season_raw_v7": {"spread": {}, "total_variant_b_observed_weather": {}}}
    for s in ("2021", "2022", "2023", "2024"):
        out["per_season_raw_v7"]["spread"][s] = {k: rp["spread"]["by_season"][s].get(k) for k in keep}
        out["per_season_raw_v7"]["total_variant_b_observed_weather"][s] = {
            k: rp["total"]["by_season_variant_b"][s].get(k) for k in keep
        }
    tr_sp = sh["markets"]["spread"]["windows"]["train"]
    tr_tt = sh["markets"]["total"]["windows"]["train"]
    out["train_window_2021-09-09_to_2024-09-26"] = {
        "spread_v7_v71_raw_equals_served": tr_sp["raw"],
        "total_v7_raw": tr_tt["raw"],
        "total_v71_shrunk_served": tr_tt["shrunk"],
        "total_v71_slope_s": sh["markets"]["total"]["slope_fit_train"]["stored_probability_logit_slope"],
    }
    out["paired_possible"] = False
    out["why_not_paired"] = (
        "outputs/nfl/nfl_v7_replay.json holds per-season aggregates and 110 Flat-ledger rows from the 2026 "
        "locked period; nfl_v71_shrink.json and nfl_v72_spread_shrink.json hold window aggregates only. "
        "No per-game 2021-2024 predictions are stored, and regenerating them would need the replay "
        "harness, which also reads 2025-2026 games and writes calibrators/config. Not done."
    )
    out["design_informed"] = (
        "v7.x was fitted and calibrated on 2021-2024 data, so these figures are in-sample for the "
        "incumbent while the anchored form above is strictly walk-forward."
    )
    return out


def f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def ci_str(c: dict[str, Any], nd: int = 4) -> str:
    return f"{c['diff']:+.{nd}f} [{c['ci_lo']:+.{nd}f}, {c['ci_hi']:+.{nd}f}]"


def main() -> None:
    t0 = time.time()
    m06 = _load_06()
    df, _ = m06.build_dataset(True)
    assert int(df["season"].max()) <= 2024
    df = df.sort(["season", "gameday", "game_id"])
    ev = df.filter(pl.col("season") >= 2017)
    seasons = ev["season"].to_numpy()
    n = len(ev)
    assert n == 2209

    p_margin = m06.walk_forward(df, m06.JR_FULL_MARGIN, "result", fit_intercept=False)
    p_total = m06.walk_forward(df, [*m06.JR_TOTAL_NOWX, "dome_live"], "total", fit_intercept=True)
    assert len(p_margin) == n and len(p_total) == n

    spec = {
        "spread (cover)": (ev["market_margin"].to_numpy(), p_margin, ev["result"].to_numpy()),
        "total (over)": (ev["total_line"].to_numpy(), p_total, ev["total"].to_numpy()),
    }
    results: dict[str, Any] = {}
    for wname, first in WINDOWS.items():
        results[wname] = {}
        for mname, (line, model, actual) in spec.items():
            r = evaluate_market(m06, mname, line, model, actual, seasons, first)
            results[wname][mname] = r
            print(
                f"{wname} {mname:15s} n={r['mae']['n']} anchoredMAE={r['mae']['anchored_mae']:.4f} "
                f"lineMAE={r['mae']['line_mae']:.4f} diff={r['mae']['vs_line']['diff']:+.4f} "
                f"CI=[{r['mae']['vs_line']['ci_lo']:+.4f},{r['mae']['vs_line']['ci_hi']:+.4f}] "
                f"Brier={r['prob']['anchored_brier']:.5f} slope={r['prob']['calibration_slope']:.3f}",
                flush=True,
            )

    inc = incumbent_aggregates()
    out = {
        "meta": {
            "script": "scripts/nfl_research/v9_study/07_anchored_check.py",
            "locked_holdout": "2025-2026 never loaded",
            "fit_seasons_rule": "k and sigma fitted on walk-forward seasons 2018..s-1 for evaluation season s",
            "bootstrap": {"draws": m06.N_BOOT, "seed": m06.BOOT_SEED},
            "models": {
                "total": "06 Joint Ridge, no weather, live-style dome flag",
                "spread": "06 Joint Ridge Full",
            },
            "probability_form": "Normal(anchored mean, train-only residual sigma), P(actual > line), pushes excluded",
            "runtime_seconds": round(time.time() - t0, 1),
        },
        "results": results,
        "incumbents": inc,
    }
    (DATA_DIR / "07_anchored_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    write_md(out)
    print(f"Done in {time.time() - t0:.0f}s", flush=True)


def write_md(out: dict[str, Any]) -> None:
    L: list[str] = []
    L.append("# NFL anchored-form check (script 07)")
    L.append("")
    L.append(
        "Served form: anchored = line + k * (model - line). k is the least-squares slope of "
        "(actual - line) on (model - line) over earlier seasons' walk-forward predictions "
        "(2018 to s-1 for season s); sigma is the residual RMS of the anchored mean on the same earlier "
        "seasons. Models are the fixed 06 ones (total: Joint Ridge, no weather, live-style dome flag; "
        "spread: Joint Ridge Full). Seasons 2024 and earlier only; 2025-2026 never loaded. Paired "
        f"bootstrap: {out['meta']['bootstrap']['draws']} draws, seed {out['meta']['bootstrap']['seed']}. "
        "Negative MAE or Brier difference means the anchored form is better. Cover/over probability is "
        "Normal(anchored mean, sigma) for the event actual > line, pushes excluded; the baseline is a flat 50%."
    )
    L.append("")
    L.append(
        "Reading guide: the line is the closing line from the nflverse schedule. This check exists to "
        "apply the served-form decision rule, not to frame model quality against the market."
    )
    L.append("")
    for wname, wres in out["results"].items():
        L.append(f"## Evaluation seasons {wname}")
        L.append("")
        if wname == "2019-2024":
            L.append(
                "Seasons 2019 and 2020 fit k on only one and two prior seasons (267 and 534 games), so "
                "their k is noisy; this window is shown because the question asked for it."
            )
            L.append("")
        L.append("### Point-error: anchored vs line alone")
        L.append("")
        L.append(
            "| Market | N | Anchored MAE | Line MAE | Model-alone MAE | Diff anchored - line [95% CI] | CI excl. 0 | Seasons anchored better | Bias anchored | Bias line | Bias model |"
        )
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for mname, r in wres.items():
            m = r["mae"]
            c = m["vs_line"]
            L.append(
                f"| {mname} | {m['n']} | {f(m['anchored_mae'])} | {f(m['line_mae'])} | {f(m['model_alone_mae'])} | "
                f"{ci_str(c)} | {'YES' if c['ci_excludes_zero'] else 'no'} | {c['seasons_variant_better']}/{c['n_seasons']} | "
                f"{m['anchored_bias']:+.3f} | {m['line_bias']:+.3f} | {m['model_alone_bias']:+.3f} |"
            )
        L.append("")
        L.append("Per-season MAE and fitted k / sigma:")
        L.append("")
        L.append("| Market | Season | N | Anchored MAE | Line MAE | Diff | k | sigma |")
        L.append("|---|---|---|---|---|---|---|---|")
        for mname, r in wres.items():
            m = r["mae"]
            for s, v in m["per_season_mae"].items():
                L.append(
                    f"| {mname} | {s} | {v['n']} | {f(v['anchored'])} | {f(v['line'])} | "
                    f"{v['anchored'] - v['line']:+.4f} | {m['k_by_season'][s]:.3f} | {m['sigma_by_season'][s]:.2f} |"
                )
        L.append("")
        L.append("### Cover / over probability: anchored Normal vs flat 50%")
        L.append("")
        L.append(
            "| Market | N (non-push) | Anchored Brier | 50% Brier | Brier diff [95% CI] | Anchored log loss | 50% log loss | Log loss diff [95% CI] | CI excl. 0 (Brier / LL) | Calibration slope [95% CI] | Mean abs distance from 50% | Side correct |"
        )
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for mname, r in wres.items():
            p = r["prob"]
            b, ll = p["brier_vs_50"], p["log_loss_vs_50"]
            L.append(
                f"| {mname} | {p['n_non_push']} | {f(p['anchored_brier'], 5)} | 0.25000 | {ci_str(b, 5)} | "
                f"{f(p['anchored_log_loss'], 5)} | {f(p['baseline50_log_loss'], 5)} | {ci_str(ll, 5)} | "
                f"{'YES' if b['ci_excludes_zero'] else 'no'} / {'YES' if ll['ci_excludes_zero'] else 'no'} | "
                f"{p['calibration_slope']:.3f} [{p['calibration_slope_ci'][0]:.3f}, {p['calibration_slope_ci'][1]:.3f}] | "
                f"{p['mean_abs_distance_from_50']:.4f} | {p['side_correct']:.4f} |"
            )
        L.append("")
        L.append("Per-season Brier (anchored; the flat 50% baseline is 0.25000 every season):")
        L.append("")
        L.append("| Market | Season | N | Brier | Log loss |")
        L.append("|---|---|---|---|---|")
        for mname, r in wres.items():
            for s, v in r["prob"]["per_season"].items():
                L.append(f"| {mname} | {s} | {v['n']} | {f(v['brier'], 5)} | {f(v['log_loss'], 5)} |")
        L.append("")

    inc = out["incumbents"]
    L.append("## Incumbents v7.1 (total) and v7.2 (spread): aggregates only, design-informed")
    L.append("")
    L.append(f"Paired comparison on game id was not possible. {inc['why_not_paired']}")
    L.append("")
    L.append(inc["design_informed"])
    L.append("")
    L.append(
        "Raw v7 engine per-season aggregates (spread = v7 = v7.1 unshrunk; total = variant B using the game's observed weather, raw, before the v7.1 shrink):"
    )
    L.append("")
    L.append("| Market | Season | N | Brier | Log loss | Calibration slope | Favoured-side hit |")
    L.append("|---|---|---|---|---|---|---|")
    for mk, lab in (
        ("spread", "spread v7"),
        ("total_variant_b_observed_weather", "total v7 (observed weather)"),
    ):
        for s, v in inc["per_season_raw_v7"][mk].items():
            slope = v["calibration_slope"]
            L.append(
                f"| {lab} | {s} | {v['n']} | {f(v['brier'], 5)} | {f(v['log_loss'], 5)} | "
                f"{'n/a' if slope is None else f'{slope:.3f}'} | {f(v['hit_rate_favoured_side'], 4)} |"
            )
    L.append("")
    tw = inc["train_window_2021-09-09_to_2024-09-26"]
    L.append(
        "Served-form aggregates over 2021-09-09 to 2024-09-26 (the 11-23 shrink-fit train window, entirely inside 2021-2024):"
    )
    L.append("")
    L.append("| Model | N | Brier | Log loss | Calibration slope |")
    L.append("|---|---|---|---|---|")
    rows = (
        ("spread v7.1 / v7.2 (no shrink in this window)", tw["spread_v7_v71_raw_equals_served"]),
        ("total v7 raw", tw["total_v7_raw"]),
        (f"total v7.1 served (shrink s = {tw['total_v71_slope_s']})", tw["total_v71_shrunk_served"]),
    )
    for lab, v in rows:
        L.append(
            f"| {lab} | {v['n']} | {f(v['brier'], 5)} | {f(v['log_loss'], 5)} | {v['calibration_slope']:.3f} |"
        )
    L.append("")
    L.append(
        "These cover slightly different game sets (the incumbent train window ends 2024-09-26, "
        "so it excludes late-2024 games; the per-season rows use decided games like mine), so they sit "
        "beside the anchored table above rather than being differenced against it."
    )
    L.append("")
    L.append(f"Runtime: {out['meta']['runtime_seconds']} s. Raw numbers: 07_anchored_check.json.")
    (DATA_DIR / "07_anchored_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
