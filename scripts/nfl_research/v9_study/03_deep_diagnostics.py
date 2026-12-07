# ruff: noqa -- exploratory script from the closed NFL v9 study, kept as run (docs/research/nfl_v9_study_2026-12-06.md)
"""Deep NFL diagnostics on 2016-2024 (2025-2026 locked):
1. Compare incumbent v7.2 spread & v7.1 total (2021-2024) vs baselines.
2. Inspect univariate correlations, scoring era drift, surface/altitude/div/weather effects,
   and residual heteroskedasticity for margin & total.
3. Evaluate Joint Ridge opponent-adjusted ratings + QB rating + optimal market blending & PMF.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import replay_nfl_v7_all_settled as v7_replay  # noqa: E402
from model_prediction.calibration import calibration_metrics  # noqa: E402
from model_prediction.models.nfl_spread_v7 import NFLSpreadModelV7  # noqa: E402
from model_prediction.models.nfl_total_v7 import NFLTotalModelV7  # noqa: E402

DATA_DIR = REPO / "outputs" / "nfl_research" / "v9_study"


def _clip(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def _norm_cdf(x: float, mu: float, sd: float) -> float:
    return 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))


def benchmark_incumbent_v7(schedule: pl.DataFrame) -> dict[str, Any]:
    """Run exact v7.2 spread & v7.1 total on 2021-2024 games."""
    v7_replay.DATA = REPO / "data"
    snap = v7_replay.latest_snapshot_dir()
    store, _ = v7_replay.build_store(snap)
    sp_art = json.loads((REPO / "config/models/nfl-spread-structural-v7.2.json").read_text(encoding="utf-8"))
    tot_art = json.loads((REPO / "config/models/nfl-total-structural-v7.1.json").read_text(encoding="utf-8"))
    sp_model = NFLSpreadModelV7.from_artifact(sp_art)
    tot_model = NFLTotalModelV7.from_artifact(tot_art)
    qbs = v7_replay.QBResolver(snap)
    injs = v7_replay.InjuryResolver()

    from datetime import datetime, timedelta
    from model_prediction.domain import EASTERN, parse_utc

    rows = []
    dev_21_24 = schedule.filter((pl.col("season") >= 2021) & (pl.col("season") <= 2024)).sort(
        ["gameday", "game_id"]
    )
    for g in dev_21_24.iter_rows(named=True):
        gt = g["gametime"] or "13:00"
        start = (
            datetime.fromisoformat(f"{g['gameday']}T{gt}:00")
            .replace(tzinfo=EASTERN)
            .astimezone(v7_replay.UTC)
        )
        dec = start - timedelta(hours=6)
        is_dome = g["roof"] in ("dome", "closed")
        wind = 0.0 if is_dome else (float(g["wind"]) if g["wind"] is not None else None)
        temp = 70.0 if is_dome else (float(g["temp"]) if g["temp"] is not None else None)
        # Note: v7 takes spread_home_line where negative = home favored
        spread_home_line = -float(g["spread_line"])
        out = v7_replay.price_game(
            store=store,
            spread_model=sp_model,
            total_model=tot_model,
            qbs=qbs,
            injuries=injs,
            home=g["home_team"],
            away=g["away_team"],
            start=start,
            decision_time=dec,
            spread_home_line=spread_home_line,
            total_line=float(g["total_line"]),
            is_neutral=(g["location"] == "Neutral"),
            home_rest=int(g["home_rest"]),
            away_rest=int(g["away_rest"]),
            is_dome=is_dome,
            wind=wind,
            temp=temp,
        )
        rows.append(
            {
                "game_id": g["game_id"],
                "season": int(g["season"]),
                "result": float(g["result"]),
                "total": float(g["total"]),
                "market_margin": float(g["spread_line"]),
                "total_line": float(g["total_line"]),
                "v72_margin": float(out["margin"]),
                "v72_p_home_cover": float(out["p_home_cover"]),
                "v72_p_home_win": float(out["p_home_win"]),
                "v71_total": float(out["total_b"]),
                "v71_p_over": float(out["p_over_b"]),
            }
        )

    df = pl.DataFrame(rows)
    res_m = df["result"].to_numpy()
    mkt_m = df["market_margin"].to_numpy()
    v72_m = df["v72_margin"].to_numpy()
    res_t = df["total"].to_numpy()
    mkt_t = df["total_line"].to_numpy()
    v71_t = df["v71_total"].to_numpy()

    sp_mask = res_m != mkt_m
    y_cov = (res_m[sp_mask] > mkt_m[sp_mask]).astype(int)
    p_cov = df["v72_p_home_cover"].to_numpy()[sp_mask]
    m_sp = calibration_metrics([_clip(p) for p in p_cov], y_cov.tolist())

    tot_mask = res_t != mkt_t
    y_ov = (res_t[tot_mask] > mkt_t[tot_mask]).astype(int)
    p_ov = df["v71_p_over"].to_numpy()[tot_mask]
    m_tot = calibration_metrics([_clip(p) for p in p_ov], y_ov.tolist())

    win_mask = res_m != 0
    y_w = (res_m[win_mask] > 0).astype(int)
    p_w = df["v72_p_home_win"].to_numpy()[win_mask]
    m_win = calibration_metrics([_clip(p) for p in p_w], y_w.tolist())

    print("=== INCUMBENT v7.2 / v7.1 BENCHMARK (2021-2024, N=%d) ===" % df.height)
    print(
        f"v7.2 Margin MAE={np.mean(np.abs(res_m - v72_m)):.4f}, RMSE={np.sqrt(np.mean((res_m - v72_m) ** 2)):.4f}, Bias={np.mean(v72_m - res_m):+.4f}"
    )
    print(
        f"Mkt  Margin MAE={np.mean(np.abs(res_m - mkt_m)):.4f}, RMSE={np.sqrt(np.mean((res_m - mkt_m) ** 2)):.4f}, Bias={np.mean(mkt_m - res_m):+.4f}"
    )
    print(
        f"v7.2 Cover (n={len(y_cov)}): Brier={m_sp['brier_score']:.5f}, LogLoss={m_sp['log_loss']:.5f}, Slope={m_sp['calibration_slope']:.3f}, ECE={m_sp['expected_calibration_error']:.4f}, FavHit={np.mean((p_cov >= 0.5) == y_cov):.4f}"
    )
    print(
        f"v7.2 Win   (n={len(y_w)}): Brier={m_win['brier_score']:.5f}, LogLoss={m_win['log_loss']:.5f}, Slope={m_win['calibration_slope']:.3f}, FavHit={np.mean((p_w >= 0.5) == y_w):.4f}"
    )
    print(
        f"v7.1 Total  MAE={np.mean(np.abs(res_t - v71_t)):.4f}, RMSE={np.sqrt(np.mean((res_t - v71_t) ** 2)):.4f}, Bias={np.mean(v71_t - res_t):+.4f}"
    )
    print(
        f"Mkt  Total  MAE={np.mean(np.abs(res_t - mkt_t)):.4f}, RMSE={np.sqrt(np.mean((res_t - mkt_t) ** 2)):.4f}, Bias={np.mean(mkt_t - res_t):+.4f}"
    )
    print(
        f"v7.1 Over  (n={len(y_ov)}): Brier={m_tot['brier_score']:.5f}, LogLoss={m_tot['log_loss']:.5f}, Slope={m_tot['calibration_slope']:.3f}, ECE={m_tot['expected_calibration_error']:.4f}, FavHit={np.mean((p_ov >= 0.5) == y_ov):.4f}"
    )
    return {"df": df}


def inspect_data_physics(schedule: pl.DataFrame) -> None:
    """Inspect scoring trends, weather, surface, div_game, and residual heteroskedasticity (2015-2024)."""
    dev = schedule.filter(pl.col("season") <= 2024)
    print("\n=== SEASON SCORING & HFA TRENDS (2015-2024) ===")
    by_s = (
        dev.group_by("season")
        .agg(
            [
                pl.len().alias("n"),
                pl.col("total").mean().alias("avg_total"),
                pl.col("total_line").mean().alias("avg_tot_line"),
                pl.col("result").mean().alias("avg_margin"),
                pl.col("spread_line").mean().alias("avg_sp_line"),
                (pl.col("result") - pl.col("spread_line")).std().alias("sp_res_sd"),
                (pl.col("total") - pl.col("total_line")).std().alias("tot_res_sd"),
            ]
        )
        .sort("season")
    )
    print(by_s)

    # Check residual SD slices
    dev = dev.with_columns(
        [
            (pl.col("result") - pl.col("spread_line")).alias("m_res"),
            (pl.col("total") - pl.col("total_line")).alias("t_res"),
            pl.col("roof").is_in(["dome", "closed"]).alias("is_dome"),
            (pl.col("game_type") != "REG").alias("is_po"),
        ]
    )
    print("\n=== RESIDUAL SLICES (2015-2024) ===")
    for name, filt in [
        ("all", pl.lit(True)),
        ("dome", pl.col("is_dome")),
        ("outdoor", ~pl.col("is_dome")),
        ("|spread| >= 8", pl.col("spread_line").abs() >= 8.0),
        ("|spread| < 8", pl.col("spread_line").abs() < 8.0),
        ("div_game=1", pl.col("div_game") == 1),
        ("div_game=0", pl.col("div_game") == 0),
        ("playoffs", pl.col("is_po")),
        ("week <= 4", pl.col("week") <= 4),
        ("week == 18", (pl.col("season") >= 2021) & (pl.col("week") == 18)),
        ("total_line >= 48", pl.col("total_line") >= 48.0),
        ("total_line < 42", pl.col("total_line") < 42.0),
        ("wind >= 12 (out)", (~pl.col("is_dome")) & (pl.col("wind") >= 12.0)),
        ("wind >= 15 (out)", (~pl.col("is_dome")) & (pl.col("wind") >= 15.0)),
        ("temp < 32 (out)", (~pl.col("is_dome")) & (pl.col("temp") < 32.0)),
        ("turf (out)", (~pl.col("is_dome")) & (pl.col("surface").str.contains("turf"))),
        ("grass (out)", (~pl.col("is_dome")) & (pl.col("surface") == "grass")),
        ("DEN home", pl.col("home_team") == "DEN"),
        ("short week (any rest<=5)", (pl.col("home_rest") <= 5) | (pl.col("away_rest") <= 5)),
        ("bye (home_rest>=12)", pl.col("home_rest") >= 12),
        ("bye (away_rest>=12)", pl.col("away_rest") >= 12),
    ]:
        sub = dev.filter(filt)
        if sub.height < 10:
            continue
        m_mean = sub["m_res"].mean()
        m_sd = sub["m_res"].std()
        t_mean = sub["t_res"].mean()
        t_sd = sub["t_res"].std()
        ov_rate = (
            sub.filter(pl.col("total") != pl.col("total_line"))
            .select((pl.col("total") > pl.col("total_line")).mean())
            .item()
        )
        hcov_rate = (
            sub.filter(pl.col("result") != pl.col("spread_line"))
            .select((pl.col("result") > pl.col("spread_line")).mean())
            .item()
        )
        print(
            f"  {name:24s} n={sub.height:4d} | m_res={m_mean:+.2f} (sd={m_sd:.2f}) hcov={hcov_rate:.3f} | t_res={t_mean:+.2f} (sd={t_sd:.2f}) over={ov_rate:.3f}"
        )


def main() -> None:
    schedule = pl.read_parquet(DATA_DIR / "schedule_2015_2026.parquet")
    benchmark_incumbent_v7(schedule)
    inspect_data_physics(schedule)


if __name__ == "__main__":
    main()
