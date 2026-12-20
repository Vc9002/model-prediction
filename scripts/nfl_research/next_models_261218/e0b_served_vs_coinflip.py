"""E0b: served v7.2 / v7.1 probabilities against a constant 50% on the 2021-2024 replay archive.

Design-informed (v7.x were fitted on these seasons). Descriptive baseline for later spread/total candidates.
Total uses p_over_v71_a (no weather): live has only a forecast, and the `_b` column uses recorded weather.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/nfl_research/next_models_261218"
SEED, DRAWS, EPS = 261218, 5000, 1e-6


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def block(df: pd.DataFrame, pcol: str, ycol: str, rng: np.random.Generator) -> list[str]:
    d = df.dropna(subset=[ycol]).copy()
    y, p = d[ycol].to_numpy(dtype=float), d[pcol].to_numpy(dtype=float)
    diff = _ll(p, y) - np.log(2.0)
    bdiff = (p - y) ** 2 - 0.25
    d["wk"] = pd.to_datetime(d["date"]).dt.isocalendar().week.astype(int)
    idx = list(d.groupby(["season", "wk"]).indices.values())
    boot = []
    for _ in range(DRAWS):
        pick = [idx[i] for i in rng.integers(0, len(idx), len(idx))]
        cat = np.concatenate(pick)
        boot.append(diff[cat].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    seasons = d.assign(diff=diff).groupby("season")["diff"].mean()
    return [
        (
            f"| {pcol} | {len(y)} | {((p - y) ** 2).mean():.4f} | {bdiff.mean():+.5f} | {diff.mean():+.5f} "
            f"[{lo:+.5f}, {hi:+.5f}] | {int((seasons < 0).sum())} of {len(seasons)} |"
        )
    ]


def main() -> None:
    df = pd.read_parquet(OUT / "e0_v7x_replay_2021_2024.parquet")
    assert df["season"].max() <= 2024
    rng = np.random.default_rng(SEED)
    lines = [
        "# E0b: served v7.2 / v7.1 vs a constant 50%, 2021-2024 (design-informed)",
        "",
        "Negative is better than 50%. 95% block bootstrap by season-week, 5,000 draws. Pushes excluded.",
        "",
        "| Probability | n | Brier | Brier - 0.25 | Log-loss diff vs 50% [95% CI] | Seasons better |",
        "|---|---|---|---|---|---|",
    ]
    lines += block(df, "p_home_cover_v72", "home_cover", rng)
    lines += block(df, "p_home_cover_raw", "home_cover", rng)
    lines += block(df, "p_over_v71_a", "over", rng)
    lines += block(df, "p_over_v71_b", "over", rng)
    lines += ["", "`p_over_v71_b` uses recorded game-time weather (leak); shown only to size the leak."]
    (OUT / "e0b_served_vs_coinflip.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
