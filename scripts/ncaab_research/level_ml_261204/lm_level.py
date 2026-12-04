"""NCAAB-5: a trailing, shrunk level correction on ncaab-total-v6, against v6 and v6.1.

The correction is c = sum(w * (actual - R)) / (sum(w) + K) over Division-I games of the same season dated
strictly before the game's ET day (R is v6's line-free raw total), applied as v6.1 applies its level:
mean' = E + z * c, with E v6's served mean and z = sample / (sample + 4). It restarts at zero each season.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from datetime import date
from typing import Any

import lm_stats as st
import numpy as np
from lm_data import REPO, assert_unsealed

CHALLENGER_PATH = REPO / "scripts" / "ncaab_research" / "total_v6_1" / "challenger.py"
V61_ARTIFACT = REPO / "config" / "models" / "research" / "ncaab-total-v6.1.json"

# name -> (window, shrink constant K in games). Order is the tie-break order (simplest, most shrunk first).
VARIANTS: dict[str, tuple[str, float]] = {
    "std_k500": ("std", 500.0),
    "std_k100": ("std", 100.0),
    "w28_k500": ("w28", 500.0),
    "w28_k100": ("w28", 100.0),
    "w14_k500": ("w14", 500.0),
    "w14_k100": ("w14", 100.0),
    "h14_k500": ("h14", 500.0),
    "h14_k100": ("h14", 100.0),
}
SELECT_SEASONS = (2023, 2024, 2025)
COMPARATOR_SEASONS = (2024, 2025)  # seasons with an earlier replayed season to fit the walk-forward arms on
FINAL_SEASON = 2026
V61_HOLDOUT_START = "2025-12-08"
TIE_BAND = 0.005  # points of MAE
SAMPLE_BUCKETS = ((0, 5), (5, 10), (10, 20), (20, 1000))


def challenger() -> Any:
    """The v6.1 research module, for its fit functions and over/under arithmetic only."""
    name = "_total_v6_1_challenger"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, CHALLENGER_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {CHALLENGER_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def trailing_offsets(rows: list[dict[str, Any]], window: str, k: float) -> np.ndarray:
    """The correction c for every row, from residuals on strictly earlier ET dates of the same season."""
    daily: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for r in rows:
        if r["d1"] and r.get("y") is not None:
            cell = daily[int(r["season_year"])][date.fromisoformat(r["date"]).toordinal()]
            cell[0] += float(r["y"]) - float(r["R"])
            cell[1] += 1.0
    cache: dict[tuple[int, int], float] = {}
    out = np.zeros(len(rows))
    for i, r in enumerate(rows):
        key = (int(r["season_year"]), date.fromisoformat(r["date"]).toordinal())
        if key not in cache:
            total = count = 0.0
            for day, (resid, n) in daily.get(key[0], {}).items():
                age = key[1] - day
                if age < 1:
                    continue
                if window == "std":
                    w = 1.0
                elif window in ("w14", "w28"):
                    w = 1.0 if age <= int(window[1:]) else 0.0
                elif window == "h14":
                    w = 0.5 ** (age / 14.0)
                else:
                    raise ValueError(f"unknown window {window!r}")
                total += w * resid
                count += w * n
            cache[key] = total / (count + k)
        out[i] = cache[key]
    return out


def to_challenger_rows(rows: list[dict[str, Any]]) -> list[Any]:
    ch = challenger()
    return [
        ch.Row(
            event_id=str(r["event_id"]),
            date=r["date"],
            season_year=int(r["season_year"]),
            R=float(r["R"]),
            E=float(r["E"]),
            S=float(r["S"]),
            sample=int(r["sample"]),
            close=None if r.get("close") is None else float(r["close"]),
            y=int(r["y"]),
            p_over=float(r["p_over"]),
            p_under=float(r["p_under"]),
            p_push=float(r["p_push"]),
        )
        for r in rows
    ]


def walk_forward_v61(rows: list[dict[str, Any]], season: int) -> dict[str, Any] | None:
    """v6.1's selected form (L2 level, P1 over/under scale) and the fixed L1 shift, fitted on earlier seasons."""
    train = [r for r in rows if int(r["season_year"]) < season]
    if not train:
        return None
    ch = challenger()
    crows = to_challenger_rows(train)
    constant = ch.pinned_credibility_constant()
    edges, _ = ch.merged_bucket_edges(crows)
    levels = ch.fit_levels(crows, edges)
    ou = ch.fit_ou_scale(crows, ch.make_params(constant, edges, a=levels["L2"]))
    return {
        "train_rows": len(train),
        "edges": list(edges),
        "a_fixed": levels["L1"][0],
        "a_bucket": list(levels["L2"]),
        "k_ou": ou["k_ou"],
    }


def season_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    constant = challenger().pinned_credibility_constant()
    sample = np.array([r["sample"] for r in rows], float)
    return {
        "R": np.array([r["R"] for r in rows], float),
        "E": np.array([r["E"] for r in rows], float),
        "S": np.array([r["S"] for r in rows], float),
        "sample": sample,
        "z": sample / (sample + constant),
        "C": np.array([np.nan if r.get("close") is None else r["close"] for r in rows], float),
        "d1": np.array([r["d1"] for r in rows], bool),
        "season": np.array([r["season_year"] for r in rows], int),
        "day": np.array([r["date"] for r in rows]),
    }


def arm_table(rows: list[dict[str, Any]], variants: tuple[str, ...]) -> dict[str, dict[str, np.ndarray]]:
    """Per arm and row: served-line mean, over/under SD and line-free offset (NaN where the arm has no fit)."""
    a = season_arrays(rows)
    n = len(rows)
    arms: dict[str, dict[str, np.ndarray]] = {}

    def add(name: str, offset: np.ndarray, ou_sd: np.ndarray) -> None:
        arms[name] = {"mean": a["E"] + a["z"] * offset, "ou_sd": ou_sd, "raw": a["R"] + offset}

    add("v6", np.zeros(n), a["S"])
    fixed, bucket, k_ou = (np.full(n, np.nan) for _ in range(3))
    for season in sorted(set(a["season"].tolist())):
        fit = walk_forward_v61(rows, season)
        if fit is None:
            continue
        m = a["season"] == season
        index = np.searchsorted(np.array(fit["edges"], float), a["sample"][m], side="right")
        fixed[m] = fit["a_fixed"]
        bucket[m] = np.array(fit["a_bucket"])[index]
        k_ou[m] = fit["k_ou"]
    add("fixed_shift", fixed, a["S"])
    add("v61_level", bucket, a["S"])
    add("v61", bucket, a["S"] * k_ou)
    for name in variants:
        window, k = VARIANTS[name]
        c = trailing_offsets(rows, window, k)
        add(name, c, a["S"])
        add(f"{name}+v61disp", c, a["S"] * k_ou)
    return arms


def frozen_v61_arm(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    ch = challenger()
    params = ch.TotalCorrectionParams.from_dict(
        json.loads(V61_ARTIFACT.read_text(encoding="utf-8"))["params"]
    )
    out = [ch.correct_total(r["E"], r["S"], r["sample"], r.get("close"), params) for r in rows]
    sample = np.array([r["sample"] for r in rows], float)
    index = np.searchsorted(np.array(params.bucket_edges, float), sample, side="right")
    return {
        "mean": np.array([c.mean for c in out]),
        "ou_sd": np.array([c.ou_sd for c in out]),
        "raw": np.array([r["R"] for r in rows], float) + np.array(params.a)[index],
    }


def over_probability(close: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """P(over | not a push) at the line, with v6's push rule and clipping."""
    over, under = challenger().vec_over_under(close, mean, sd)
    return over / (over + under)


def score_window(
    rows: list[dict[str, Any]],
    arms: dict[str, dict[str, np.ndarray]],
    window: np.ndarray,
    names: tuple[str, ...],
    pairs: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    """Metrics of ``names`` and paired differences (arm minus ref) on the games of ``window``."""
    a = season_arrays(rows)
    for r, keep in zip(rows, window, strict=True):
        if keep:
            assert_unsealed(r["date"], r["season_year"])
    y = np.array([r["y"] for r in rows], float)
    lined = window & ~np.isnan(a["C"])
    graded = lined & (y != a["C"])
    line_free = window & a["d1"]
    over = (y[graded] > a["C"][graded]).astype(float)
    probs: dict[str, np.ndarray] = {}
    out: dict[str, Any] = {"arms": {}, "pairs": {}}
    for name in names:
        arm = arms[name]
        if np.isnan(arm["mean"][window]).any() or np.isnan(arm["ou_sd"][window]).any():
            raise ValueError(f"arm {name} has no fit for part of this window")
        probs[name] = over_probability(a["C"][graded], arm["mean"][graded], arm["ou_sd"][graded])
        out["arms"][name] = {
            "total_lined": st.point_metrics(arm["mean"][lined], y[lined]),
            "over_under": st.probability_metrics(probs[name], over),
            "line_free_d1": st.point_metrics(arm["raw"][line_free], y[line_free]),
        }
    for name, ref in pairs:
        e = arms[name]["mean"][lined] - y[lined]
        f = arms[ref]["mean"][lined] - y[lined]
        g = arms[name]["raw"][line_free] - y[line_free]
        h = arms[ref]["raw"][line_free] - y[line_free]
        p, q = probs[name], probs[ref]
        out["pairs"][f"{name} - {ref}"] = {
            "mae": st.paired_mean(a["day"][lined], np.abs(e), np.abs(f)),
            "abs_bias": st.paired_abs_bias(a["day"][lined], e, f),
            "over_log_loss": st.paired_mean(
                a["day"][graded], st.log_loss_rows(p, over), st.log_loss_rows(q, over)
            ),
            "over_brier": st.paired_mean(a["day"][graded], (p - over) ** 2, (q - over) ** 2),
            "line_free_mae": st.paired_mean(a["day"][line_free], np.abs(g), np.abs(h)),
            "line_free_abs_bias": st.paired_abs_bias(a["day"][line_free], g, h),
        }
    return out


def choose_variant(mae: dict[str, float]) -> str:
    """Lowest pooled MAE; within ``TIE_BAND`` the earlier entry of ``VARIANTS`` wins."""
    best = min(mae[name] for name in VARIANTS)
    return next(name for name in VARIANTS if mae[name] <= best + TIE_BAND)


def select(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if max(int(r["season_year"]) for r in rows) > max(SELECT_SEASONS):
        raise ValueError("selection rows must stop at season 2025")
    names = tuple(VARIANTS)
    arms = arm_table(rows, names)
    season = np.array([r["season_year"] for r in rows])
    pooled = score_window(
        rows,
        arms,
        np.isin(season, SELECT_SEASONS),
        ("v6", *names),
        tuple((n, "v6") for n in names),
    )
    selected = choose_variant({n: pooled["arms"][n]["total_lined"]["mae"] for n in names})
    comparator_names = ("v6", "fixed_shift", "v61_level", "v61", selected, f"{selected}+v61disp")
    comparator = score_window(
        rows, arms, np.isin(season, COMPARATOR_SEASONS), comparator_names, final_pairs(selected)
    )
    per_season = {
        str(s): score_window(rows, arms, season == s, ("v6", selected), ((selected, "v6"),))
        for s in SELECT_SEASONS
    }
    return {
        "selected": selected,
        "selection_window": pooled,
        "comparator_window_2024_2025": comparator,
        "per_season": per_season,
        "walk_forward_fits": {str(s): walk_forward_v61(rows, s) for s in SELECT_SEASONS},
    }


def final_pairs(selected: str) -> tuple[tuple[str, str], ...]:
    return (
        (selected, "v6"),
        (selected, "v61_level"),
        (selected, "fixed_shift"),
        ("v61_level", "v6"),
        ("fixed_shift", "v6"),
        (f"{selected}+v61disp", "v61"),
        ("v61", "v6"),
    )


def final(rows: list[dict[str, Any]], selected: str) -> dict[str, Any]:
    arms = arm_table(rows, (selected,))
    arms["v61_frozen"] = frozen_v61_arm(rows)
    season = np.array([r["season_year"] for r in rows])
    day = np.array([r["date"] for r in rows])
    full = season == FINAL_SEASON
    names = ("v6", "fixed_shift", "v61_level", "v61", "v61_frozen", selected, f"{selected}+v61disp")
    pairs = (*final_pairs(selected), (selected, "v61_frozen"), (f"{selected}+v61disp", "v61_frozen"))
    out: dict[str, Any] = {
        "selected": selected,
        "season_2025_26": score_window(rows, arms, full, names, pairs),
        "season_2025_26_from_dec_08": score_window(
            rows, arms, full & (day >= V61_HOLDOUT_START), names, pairs
        ),
        "walk_forward_fit": walk_forward_v61(rows, FINAL_SEASON),
    }
    offsets = trailing_offsets(rows, *VARIANTS[selected])
    sample = np.array([r["sample"] for r in rows])
    month = np.array([d[:7] for d in day])
    out["by_sample"] = {
        f"{lo}-{hi - 1}": score_window(
            rows, arms, full & (sample >= lo) & (sample < hi), ("v6", selected), ((selected, "v6"),)
        )
        for lo, hi in SAMPLE_BUCKETS
    }
    by_month = {}
    for m in sorted(set(month[full].tolist())):
        window = full & (month == m)
        scored = score_window(rows, arms, window, ("v6", "v61_level", selected), ((selected, "v6"),))
        by_month[m] = {
            "mean_offset": float(offsets[window].mean()),
            "bias": {n: v["total_lined"]["bias"] for n, v in scored["arms"].items()},
            "mae_diff": scored["pairs"][f"{selected} - v6"]["mae"],
        }
    out["by_month"] = by_month
    return out
