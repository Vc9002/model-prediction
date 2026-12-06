"""NCAAB-7 pure functions: candidate designs, expanding walk-forward fits, metrics and the pinned rule.

Pin: ``outputs/ncaab/early_261204/PIN.md``. Nothing here reads a file.

A frame row is one D1-vs-D1 game: ``season date g margin mu_v7 scale R T D_h D_a cont_h cont_a line`` plus one
column per carry-over ridge variant (``c010_l02_off`` and so on).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

EARLY_SPAN = 8.0
KNOT = 12.0  # v7's served TAIL_KNOT
DF_T = 8.0
P_CLIP = 1e-6
FIRST_FIT_SEASON = 2016
SKIPPED_SEASONS = (2021,)  # rating history only
DEV_SEASONS = (2018, 2019, 2020, 2022, 2023, 2024, 2025)
HELD_SEASON = 2026
ROSTER_SEASONS = (2019, 2020, 2023, 2024, 2025, 2026)  # seasons with a continuity value
ROSTER_DEV_SEASONS = (2020, 2023, 2024, 2025)

CARRY_GRID = (0.0, 0.1)
LAMBDA_GRID = (2, 4, 6, 10, 16)
R_GRID: tuple[float | None, ...] = (None, 0.0, 0.2, 0.4, 0.6, 0.8)  # None = v7's tier prior ("off")

CANDIDATES = ("S1", "S2", "C", "R")
ALL_ARMS = ("F", "S1", "S2", "C", "C_tier", "R0", "R")
REFERENCE = {"S1": "F", "S2": "F", "C": "F", "C_tier": "F", "R": "R0", "R0": "F", "F": None}

BOOT_N = 4000
BOOT_SEED = 17
LEVEL_95 = 0.95
LEVEL_FAMILY = 1.0 - 0.05 / len(CANDIDATES)  # 98.75%


def variant(carry: float, lam: int, r: float | None) -> str:
    prior = "off" if r is None else f"r{round(r * 100):03d}"
    return f"c{round(carry * 100):03d}_l{lam:02d}_{prior}"


def carry_grid(tier_only: bool = False) -> list[str]:
    priors = (None,) if tier_only else R_GRID
    return [variant(c, lam, r) for r in priors for lam in LAMBDA_GRID for c in CARRY_GRID]


def fade(g: np.ndarray) -> np.ndarray:
    """1 at no games played, falling to 0 at ``EARLY_SPAN`` games."""
    return np.maximum(0.0, 1.0 - np.asarray(g, float) / EARLY_SPAN)


def hinge(x: np.ndarray, knot: float = KNOT) -> np.ndarray:
    x = np.asarray(x, float)
    return np.sign(x) * np.maximum(np.abs(x) - knot, 0.0)


def centred(cont: np.ndarray, cbar: float) -> np.ndarray:
    """Continuity minus the training mean; a missing value counts as average (0)."""
    cont = np.asarray(cont, float)
    return np.where(np.isfinite(cont), cont - cbar, 0.0)


def design(df: pd.DataFrame, arm: str, extra: Mapping[str, Any]) -> np.ndarray:
    ridge_col = extra.get("ridge_col", "R")
    r, t = df[ridge_col].to_numpy(float), df["T"].to_numpy(float)
    if arm in ("F", "C", "C_tier"):
        return np.column_stack([r, t])
    e = fade(df["g"].to_numpy())
    if arm == "S1":
        return np.column_stack([r, t, e * r])
    if arm == "S2":
        h = hinge(r)
        return np.column_stack([r, t, e * r, h, e * h])
    d_h = np.nan_to_num(df["D_h"].to_numpy(float))
    d_a = np.nan_to_num(df["D_a"].to_numpy(float))
    if arm == "R0":
        return np.column_stack([r, t, e * (d_h - d_a)])
    if arm == "R":
        q_h = centred(df["cont_h"].to_numpy(), float(extra["cbar"]))
        q_a = centred(df["cont_a"].to_numpy(), float(extra["cbar"]))
        return np.column_stack([r, t, e * (d_h - d_a), e * (q_h * d_h - q_a * d_a)])
    raise ValueError(f"unknown arm {arm!r}")


def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """No intercept, as v7's combiner."""
    return np.linalg.solve(x.T @ x + 1e-6 * np.eye(x.shape[1]), x.T @ y)


def train_seasons(arm: str, season: int) -> list[int]:
    if arm in ("R", "R0"):
        return [s for s in ROSTER_SEASONS if s < season]
    return [s for s in range(FIRST_FIT_SEASON, season) if s not in SKIPPED_SEASONS]


def training_rows(df: pd.DataFrame, arm: str, season: int) -> pd.DataFrame:
    train = df[df["season"].isin(train_seasons(arm, season))]
    if train.empty or int(train["season"].max()) >= season:
        raise ValueError(f"no strictly earlier training rows for {arm} {season}")
    return train


def fit(df: pd.DataFrame, arm: str, season: int) -> dict[str, Any]:
    """Coefficients (and the carry-over choice or mean continuity) from seasons before ``season`` only."""
    train = training_rows(df, arm, season)
    y = train["margin"].to_numpy(float)
    extra: dict[str, Any] = {}
    if arm in ("C", "C_tier"):
        curve = {}
        for col in carry_grid(tier_only=arm == "C_tier"):
            x = design(train, arm, {"ridge_col": col})
            curve[col] = float(np.sqrt(np.mean((y - x @ ols(x, y)) ** 2)))
        best = min(curve, key=lambda c: curve[c])  # min keeps the first in grid order on a tie
        extra = {"ridge_col": best, "train_rmse": curve[best], "train_rmse_v7_prior": curve["c010_l02_off"]}
    if arm == "R":
        cont = np.concatenate([train["cont_h"].to_numpy(float), train["cont_a"].to_numpy(float)])
        extra = {"cbar": float(np.nanmean(cont))}
    x = design(train, arm, extra)
    return {
        "arm": arm,
        "season": season,
        "fit_seasons": train_seasons(arm, season),
        "n_train": len(train),
        "coef": [float(c) for c in ols(x, y)],
        **extra,
    }


def predict(df: pd.DataFrame, spec: Mapping[str, Any]) -> np.ndarray:
    return design(df, str(spec["arm"]), spec) @ np.asarray(spec["coef"], float)


def home_probability(mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """P(margin >= 1) under a Student-t(8) margin."""
    p = 1.0 - stats.t.cdf((0.5 - np.asarray(mu, float)) / np.asarray(scale, float), df=DF_T)
    return np.clip(p, P_CLIP, 1.0 - P_CLIP)


# ------------------------------------------------------------------------------------------------- metrics
def row_losses(y: np.ndarray, mu: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    err = np.asarray(y, float) - np.asarray(mu, float)
    win = (np.asarray(y, float) > 0).astype(float)
    p = np.asarray(p, float)
    return {
        "se": err**2,
        "ae": np.abs(err),
        "err": err,
        "logloss": -(win * np.log(p) + (1.0 - win) * np.log(1.0 - p)),
        "brier": (p - win) ** 2,
    }


def level(y: np.ndarray, mu: np.ndarray, p: np.ndarray, sign: np.ndarray | None = None) -> dict[str, float]:
    """Accuracy of one arm. ``sign`` orients the bias toward a favourite (+1 home, -1 away)."""
    if len(y) == 0:
        return {"n": 0}
    loss = row_losses(y, mu, p)
    bias = loss["err"] if sign is None else loss["err"] * sign
    return {
        "n": len(y),
        "mae": float(loss["ae"].mean()),
        "rmse": float(np.sqrt(loss["se"].mean())),
        "bias": float(bias.mean()),
        "logloss": float(loss["logloss"].mean()),
        "brier": float(loss["brier"].mean()),
    }


def paired(
    dates: np.ndarray,
    y: np.ndarray,
    mu_c: np.ndarray,
    mu_r: np.ndarray,
    p_c: np.ndarray,
    p_r: np.ndarray,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Candidate minus reference on identical games, resampling whole game dates."""
    if len(y) == 0:
        return {"n": 0}
    c, r = row_losses(y, mu_c, p_c), row_losses(y, mu_r, p_r)
    uniq, idx = np.unique(np.asarray(dates).astype(str), return_inverse=True)
    k = len(uniq)

    def by_date(v: np.ndarray) -> np.ndarray:
        return np.bincount(idx, weights=v, minlength=k)

    count = by_date(np.ones(len(y)))
    sums = {f"{m}_{a}": by_date(src[m]) for a, src in (("c", c), ("r", r)) for m in ("se", "ae")}
    sums |= {m: by_date(c[m] - r[m]) for m in ("logloss", "brier")}
    draws = np.random.default_rng(seed).multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(float)
    n_d = draws @ count
    boot = {
        "rmse": np.sqrt(draws @ sums["se_c"] / n_d) - np.sqrt(draws @ sums["se_r"] / n_d),
        "mae": draws @ (sums["ae_c"] - sums["ae_r"]) / n_d,
        "logloss": draws @ sums["logloss"] / n_d,
        "brier": draws @ sums["brier"] / n_d,
    }
    point = {
        "rmse": float(np.sqrt(c["se"].mean()) - np.sqrt(r["se"].mean())),
        "mae": float((c["ae"] - r["ae"]).mean()),
        "logloss": float((c["logloss"] - r["logloss"]).mean()),
        "brier": float((c["brier"] - r["brier"]).mean()),
    }
    out: dict[str, Any] = {"n": len(y), "n_dates": k}
    for m, values in boot.items():
        entry: dict[str, Any] = {"delta": point[m]}
        for name, lv in (("ci95", LEVEL_95), ("ci_family", LEVEL_FAMILY)):
            tail = (1.0 - lv) / 2.0
            entry[name] = [float(q) for q in np.quantile(values, [tail, 1.0 - tail])]
        out[m] = entry
    return out


def groups(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """name -> (mask, favourite sign or None). The line only defines a group and its favourite."""
    g = df["g"].to_numpy(float)
    line = df["line"].to_numpy(float)
    v7 = df["mu_v7"].to_numpy(float)
    lined = np.isfinite(line)
    al = np.abs(np.nan_to_num(line))
    ls = np.sign(np.nan_to_num(line))
    ms = np.sign(v7)
    return {
        "all": (np.ones(len(df), bool), None),
        "games_0": (g == 0, None),
        "games_1_2": ((g >= 1) & (g <= 2), None),
        "games_3_7": ((g >= 3) & (g <= 7), None),
        "games_8plus": (g >= 8, None),
        "games_lt8": (g < 8, None),
        "line_lt10": (lined & (al < 10), ls),
        "line_10_20": (lined & (al >= 10) & (al < 20), ls),
        "line_20plus": (lined & (al >= 20), ls),
        "model_lt15": (np.abs(v7) < 15, ms),
        "model_15plus": (np.abs(v7) >= 15, ms),
        "model_20plus": (np.abs(v7) >= 20, ms),
    }


def compare(df: pd.DataFrame, arm: str, with_levels: bool = True) -> dict[str, Any]:
    """Arm against served v7 and against its isolation reference, by group. ``df`` holds ``mu_<arm>``."""
    y = df["margin"].to_numpy(float)
    scale = df["scale"].to_numpy(float)
    dates = df["date"].to_numpy()
    mus = {"v7": df["mu_v7"].to_numpy(float), arm: df[f"mu_{arm}"].to_numpy(float)}
    ref = REFERENCE[arm]
    if ref:
        mus[ref] = df[f"mu_{ref}"].to_numpy(float)
    probs = {k: home_probability(v, scale) for k, v in mus.items()}
    out: dict[str, Any] = {}
    for name, (mask, sign) in groups(df).items():
        entry: dict[str, Any] = {}
        if with_levels:
            entry["levels"] = {
                k: level(y[mask], mus[k][mask], probs[k][mask], None if sign is None else sign[mask])
                for k in mus
            }
        for key, other in (("vs_v7", "v7"), ("vs_ref", ref)):
            if other:
                entry[key] = paired(
                    dates[mask], y[mask], mus[arm][mask], mus[other][mask], probs[arm][mask], probs[other][mask]
                )
        out[name] = entry
    return out


def calibration(df: pd.DataFrame) -> dict[str, Any]:
    """Descriptive: is served v7 compressed conditional on its own mean, and conditional on the line?"""
    y, mu = df["margin"].to_numpy(float), df["mu_v7"].to_numpy(float)
    g = df["g"].to_numpy(float)
    slopes = {}
    for name, mask in (
        ("games_0", g == 0),
        ("games_1_2", (g >= 1) & (g <= 2)),
        ("games_3_7", (g >= 3) & (g <= 7)),
        ("games_8plus", g >= 8),
    ):
        if mask.sum() < 3:
            continue
        x = np.column_stack([np.ones(mask.sum()), mu[mask]])
        beta = np.linalg.lstsq(x, y[mask], rcond=None)[0]
        resid = y[mask] - x @ beta
        cov = np.linalg.inv(x.T @ x) * float(resid @ resid) / (mask.sum() - 2)
        slopes[name] = {
            "n": int(mask.sum()),
            "intercept": float(beta[0]),
            "slope": float(beta[1]),
            "slope_se_iid": float(np.sqrt(cov[1, 1])),
        }
    bins = ((0, 5), (5, 10), (10, 15), (15, 20), (20, np.inf))
    out: dict[str, Any] = {"slope_on_v7_mean": slopes}
    for label, key in (("by_model_mean", "mu_v7"), ("by_line", "line")):
        ref = df[key].to_numpy(float)
        rows = {}
        for lo, hi in bins:
            mask = np.isfinite(ref) & (np.abs(np.nan_to_num(ref)) >= lo) & (np.abs(np.nan_to_num(ref)) < hi)
            if not mask.any():
                continue
            sign = np.sign(ref[mask])
            rows[f"{lo}_{hi}"] = {
                "n": int(mask.sum()),
                "favourite_bias_v7": float(((y[mask] - mu[mask]) * sign).mean()),
                "rmse_v7": float(np.sqrt(np.mean((y[mask] - mu[mask]) ** 2))),
            }
        out[label] = rows
    return out


def verdict(arm: str, dev: Mapping[str, Any], held: Mapping[str, Any]) -> dict[str, Any]:
    """The pinned rule. ``dev`` and ``held`` are ``compare`` outputs."""
    d_all, h_all = dev["all"], held["all"]
    checks = {
        "dev_rmse_vs_v7_family_ci_below_0": d_all["vs_v7"]["rmse"]["ci_family"][1] < 0,
        "dev_rmse_vs_ref_family_ci_below_0": d_all["vs_ref"]["rmse"]["ci_family"][1] < 0,
        "held_rmse_below_v7_and_ref": h_all["vs_v7"]["rmse"]["delta"] < 0
        and h_all["vs_ref"]["rmse"]["delta"] < 0,
        "held_mae_and_logloss_not_above_v7": h_all["vs_v7"]["mae"]["delta"] <= 0
        and h_all["vs_v7"]["logloss"]["delta"] <= 0,
    }
    targets = ["games_lt8"] + (["line_20plus"] if arm == "S2" else [])
    for t in targets:
        checks[f"{t}_rmse_below_v7_dev_and_held"] = (
            dev[t]["vs_v7"]["rmse"]["delta"] < 0 and held[t]["vs_v7"]["rmse"]["delta"] < 0
        )
    if all(checks.values()):
        label = "supported (exploratory)"
        if h_all["vs_ref"]["rmse"]["ci95"][1] < 0:
            label = "supported, held interval too (exploratory)"
    elif d_all["vs_ref"]["rmse"]["delta"] < 0 and h_all["vs_ref"]["rmse"]["delta"] < 0:
        label = "points only"
    else:
        label = "not supported"
    return {"verdict": label, "checks": {k: bool(v) for k, v in checks.items()}}


def season_deltas(df: pd.DataFrame, arm: str, seasons: Sequence[int]) -> dict[str, Any]:
    out = {}
    for s in seasons:
        d = df[df["season"] == s]
        y = d["margin"].to_numpy(float)
        rmse = {k: float(np.sqrt(np.mean((y - d[f"mu_{k}"].to_numpy(float)) ** 2))) for k in (arm, "v7")}
        entry = {"n": len(d), "rmse_vs_v7": rmse[arm] - rmse["v7"]}
        ref = REFERENCE[arm]
        if ref:
            entry["rmse_vs_ref"] = rmse[arm] - float(
                np.sqrt(np.mean((y - d[f"mu_{ref}"].to_numpy(float)) ** 2))
            )
        out[str(s)] = entry
    return out
