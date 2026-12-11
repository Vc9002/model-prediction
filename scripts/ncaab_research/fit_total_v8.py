"""Fit ``ncaab-total-v8`` and write ``config/models/research/ncaab-total-v8.json`` (research only).

``ncaab_total_v8.py`` shipped without an artifact. This fits what that module serves:

- Stage 1: the v7 recipe (weighted ridge on total - anchor, early prior anchor OFF), market-free.
- Stage 2: ridge on ``total - closing line`` over the 32 stage-2 features, trained on cross-fitted
  stage-1 predictions. Its penalty is chosen walk-forward on earlier out-of-fold rows only.
- Student-t scale (df 18): ``_compute_scale``'s own formula, fitted on out-of-fold NLL.

Seasons 2022 to 2025-26, the same window as v9, and the same cached features (their ``f_`` columns are
the prior-anchor-off variant). The only file written is the artifact; the table goes to stdout. The
32 stage-2 features were chosen looking at seasons up to 2025, so the table is development evidence.

Run: ``python scripts/ncaab_research/fit_total_v8.py``
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import importlib.util
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as t_dist

REPO = Path(__file__).resolve().parents[2]
# Wide on purpose: the first grid stopped at 16000 and every fold chose that edge.
ALPHA_GRID = (250.0, 1000.0, 4000.0, 8000.0, 16000.0, 32000.0, 64000.0, 128000.0, 256000.0, 512000.0)
SCALE_CLIP = (10.0, 26.0)  # NCAABTotalModelV8._compute_scale's bounds


def load_eval_v9() -> Any:
    """v9's evaluation script, for its loaders and ridge helpers. Importing it runs no stage."""
    spec = importlib.util.spec_from_file_location(
        "_eval_total_v9_for_v8", REPO / "scripts" / "ncaab_research" / "eval_total_v9.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scale_vector(params: np.ndarray, ref_total: np.ndarray, early_w: np.ndarray) -> np.ndarray:
    """Vector form of ``NCAABTotalModelV8._compute_scale`` with multiplier 1 (parity-tested)."""
    b0, b_ew, b_pace = params
    raw = np.exp(b0 + b_ew * early_w + b_pace * (ref_total - 142.0) / 14.0)
    return np.clip(raw, *SCALE_CLIP)


def fit_scale(resid: np.ndarray, ref_total: np.ndarray, early_w: np.ndarray, df_t: float) -> np.ndarray:
    def nll(params: np.ndarray) -> float:
        return float(-np.mean(t_dist.logpdf(resid, df=df_t, scale=scale_vector(params, ref_total, early_w))))

    start = np.array([math.log(15.6), 0.0, 0.0])
    res = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000})
    if not res.success:
        raise RuntimeError(f"scale fit did not converge: {res.message}")
    return res.x


def stage2_oof(
    ev9: Any,
    S2: np.ndarray,
    target: np.ndarray,
    season: np.ndarray,
    month: np.ndarray,
    lined: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Out-of-fold stage-2 residual: walk-forward for 2023-2026, month cross-fit inside 2022."""
    out = np.full(len(target), np.nan)

    def run(train: np.ndarray, test: np.ndarray) -> None:
        fit = ev9.fit_ridge_imputer(S2[train], target[train], np.ones(int(train.sum())), alpha)
        out[test] = ev9.ridge_predict(S2[test], fit)

    for s in ev9.FOLDS:
        run(lined & (season < s), lined & (season == s))
    first = lined & (season == ev9.SEASONS[0])
    for m in sorted(set(month[first])):
        run(first & (month != m), first & (month == m))
    return out


def fit(write: bool = True) -> dict[str, Any]:
    ev9 = load_eval_v9()
    from model_prediction.models.ncaab_total_v7 import V7_TOTAL_FEATURE_NAMES
    from model_prediction.models.ncaab_total_v8 import (
        NCAAB_TOTAL_V8_VERSION,
        V8_STAGE2_FEATURE_NAMES,
        V8_TOTAL_ARTIFACT_PATH,
        NCAABTotalModelV8,
    )

    df, X, _ = ev9.load_frame()  # X is the prior-anchor-off matrix
    dates = df["game_date"].astype(str)
    assert max(dates) < "2026-07-01", f"a 2026-27 game is in the training frame: {max(dates)}"
    season = df["season"].to_numpy()
    assert set(season) == set(ev9.SEASONS)
    y = df["y"].to_numpy(float)
    anchor = df["anchor"].to_numpy(float)
    early_w = df["early_w"].to_numpy(float)
    line = df["line_total"].to_numpy(float)
    lined = ~np.isnan(line)
    in_folds = np.isin(season, ev9.FOLDS)
    month = dates.str[5:7].replace({"04": "03"}).to_numpy()

    # Stage 1, cross-fitted. It must reproduce the v7 column of v9's out-of-fold frame.
    mu = ev9.core_oof(df, X, anchor, hgb=False)
    oof = pd.read_parquet(ev9.OOF_PATH)
    ids = df.loc[in_folds, "event_id"].to_numpy()
    assert list(oof["event_id"].astype(str)) == list(ids), "row order differs from v9's out-of-fold frame"
    assert np.allclose(mu[in_folds], oof["v7_raw"].to_numpy(float), atol=1e-8), "stage 1 != v9's v7_raw"

    S2 = np.full((len(df), len(V8_STAGE2_FEATURE_NAMES)), np.nan)
    S2[lined] = ev9.stage2_matrix(anchor[lined], X[lined], mu[lined], line[lined])
    target = y - line
    delta = {a: stage2_oof(ev9, S2, target, season, month, lined, a) for a in ALPHA_GRID}

    def best_alpha(rows: np.ndarray) -> float:
        return min(ALPHA_GRID, key=lambda a: ev9.rmse(target[rows] - delta[a][rows]))

    alpha_by_fold = {s: best_alpha(lined & (season < s)) for s in ev9.FOLDS}
    final_alpha = best_alpha(lined & in_folds)
    df_t = ev9.STUDENT_T_DF

    def wf_mean(alpha_for: dict[int, float]) -> np.ndarray:
        mean = mu.copy()
        for s, a in alpha_for.items():
            m = lined & (season == s)
            mean[m] = line[m] + delta[a][m]
        return mean

    ref = np.where(lined, line, mu)
    mean_v8 = wf_mean(alpha_by_fold)
    sc_la = np.full(len(df), np.nan)
    sc_mf = np.full(len(df), np.nan)
    # 2022 is training-only: its month cross-fit at the first fold's penalty.
    earlier = wf_mean({**alpha_by_fold, ev9.SEASONS[0]: alpha_by_fold[ev9.FOLDS[0]]})
    for s in ev9.FOLDS:
        train = lined & (season < s)
        params = fit_scale((y - earlier)[train], ref[train], early_w[train], df_t)
        test = season == s
        sc_la[test] = scale_vector(params, ref[test], early_w[test])
        sc_mf[test] = scale_vector(params, mu[test], early_w[test])

    final_wf = wf_mean(dict.fromkeys(ev9.FOLDS, final_alpha))
    final_rows = lined & in_folds
    scale_params = fit_scale((y - final_wf)[final_rows], ref[final_rows], early_w[final_rows], df_t)

    # Final fit on 2022 to 2025-26.
    weights = ev9.SEASON_DECAY ** (ev9.SEASONS[-1] - season)
    s1 = ev9.fit_ridge_imputer(X, y - anchor, weights, ev9.RIDGE_ALPHA)
    s2 = ev9.fit_ridge_imputer(S2[lined], target[lined], np.ones(int(lined.sum())), final_alpha)
    payload: dict[str, Any] = {
        "model_version": NCAAB_TOTAL_V8_VERSION,
        "schema_version": 1,
        "status": "research_shadow",
        "not_served": True,
        "trained_seasons": list(ev9.SEASONS),
        "n_training_games": len(df),
        "n_stage2_training_games": int(lined.sum()),
        "ridge_alpha": ev9.RIDGE_ALPHA,
        "season_decay": ev9.SEASON_DECAY,
        "s2_ridge_alpha": final_alpha,
        "s1_feature_names": list(V7_TOTAL_FEATURE_NAMES),
        "s2_feature_names": list(V8_STAGE2_FEATURE_NAMES),
        "scale_b0": float(scale_params[0]),
        "scale_b_ew": float(scale_params[1]),
        "scale_b_pace": float(scale_params[2]),
        "scale_multiplier": 1.0,
        "student_t_df": float(df_t),
        "min_edge": 0.035,
        "max_edge": 0.12,
        "base_units": 1.0,
        "max_units": 2.0,
        "dynamic_sizing_enabled": True,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    for prefix, (medians, scales, coef, intercept) in (("s1", s1), ("s2", s2)):
        payload[f"{prefix}_feature_means"] = [float(v) for v in medians]
        payload[f"{prefix}_feature_scales"] = [float(v) for v in scales]
        payload[f"{prefix}_ridge_weights"] = [float(v) for v in coef]
        payload[f"{prefix}_intercept"] = float(intercept)
    payload["artifact_hash"] = ev9.artifact_hash(payload)
    NCAABTotalModelV8.from_artifact(payload, **ev9.extractor_kwargs())  # shape check before writing
    if write:
        ev9.write_json(V8_TOTAL_ARTIFACT_PATH, payload)
        ev9.load_verified_artifact(V8_TOTAL_ARTIFACT_PATH)

    return {
        "payload": payload,
        "oof": oof,
        "v8_raw": mu[in_folds],
        "v8_mu": mean_v8[in_folds],
        "v8_sc": sc_la[in_folds],
        "v8_sc_mf": sc_mf[in_folds],
        "alpha_by_fold": alpha_by_fold,
        "final_alpha": final_alpha,
        "alpha_rmse": {a: ev9.rmse(target[final_rows] - delta[a][final_rows]) for a in ALPHA_GRID},
        "ev9": ev9,
    }


def print_table(result: dict[str, Any]) -> None:
    ev9, oof = result["ev9"], result["oof"]
    y = oof["y"].to_numpy(float)
    season = oof["season"].to_numpy()
    line = oof["line_total"].to_numpy(float)
    col = {c: oof[c].to_numpy(float) for c in oof.columns if c.startswith(("v6_", "v7_", "v9_"))}
    t = ev9.STUDENT_T_DF
    modes = {
        "line-aware (lined games; v7 here = v7 mean pulled to the line with v9's weight)": (
            ~np.isnan(line),
            {
                "v6": (col["v6_mu"], col["v6_sd"], None),
                "v7": (col["v7_mu"], col["v7_sc"], t),
                "v8": (result["v8_mu"], result["v8_sc"], t),
                "v9": (col["v9_mu"], col["v9_sc"], t),
            },
        ),
        "market-free (all games; v7 as it would be served, v8 = stage 1)": (
            np.ones(len(oof), dtype=bool),
            {
                "v6": (col["v6_raw"], col["v6_sd"], None),
                "v7": (col["v7_raw"], col["v7_sc"], t),
                "v8": (result["v8_raw"], result["v8_sc_mf"], t),
                "v9": (col["v9_raw"], col["v9_sc"], t),
            },
        ),
    }
    for title, (mask, models) in modes.items():
        print(f"\n[{title}]")
        print(f"{'season':8}{'model':6}{'n':>7}{'RMSE':>10}{'MAE':>10}{'bias':>8}{'NLL':>10}")
        for label, rows in [(str(s), mask & (season == s)) for s in ev9.FOLDS] + [("pooled", mask)]:
            for name, (mu, sc, df_t) in models.items():
                r = ev9.accuracy_metrics(y[rows], mu[rows], sc[rows], df_t, None)
                print(
                    f"{label:8}{name:6}{r['n']:>7}{r['rmse']:>10.4f}{r['mae']:>10.4f}{r['bias']:>+8.2f}{r['nll']:>10.5f}"
                )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true", help="fit and print without writing the artifact")
    args = ap.parse_args(argv)
    result = fit(write=not args.no_write)
    p = result["payload"]
    print(f"stage-2 alpha by fold: {result['alpha_by_fold']}; final: {result['final_alpha']}")
    print(
        "stage-2 pooled lined RMSE by alpha: "
        + ", ".join(f"{a:g}={v:.4f}" for a, v in result["alpha_rmse"].items())
    )
    print(f"scale b0={p['scale_b0']:.5f} b_ew={p['scale_b_ew']:.5f} b_pace={p['scale_b_pace']:.5f}")
    print(f"artifact_hash {p['artifact_hash']} written={not args.no_write}")
    print_table(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
