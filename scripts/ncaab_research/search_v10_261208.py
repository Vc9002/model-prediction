"""100+ variant search for NCAAB spread and total v10 (operator 2026-12-08: "improve v9 100 times").

Stages: ``grid`` writes the variant list and the rule; ``search`` sees only seasons through 2023-24 and freezes
one winner per market; ``confirm`` then scores that winner, once, on 2024-25 and 2025-26. Every forecast is
without the betting line: a line weight cannot change a pick. No 2026-27 game is loaded here.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections.abc import Callable
from typing import Any

import eval_spread_v9 as sp
import eval_total_v9 as tv
import eval_v10_round2 as r2
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, HuberRegressor
from sklearn.neural_network import MLPRegressor

OUT = r2.REPO / "outputs" / "ncaab" / "search_v10"
PLAN = r2.REPO / ".planning" / "quick" / "261208-n10-ncaab-v10" / "SEARCH_PLAN.md"
LIBRARY = r2.REPO / "data" / "research" / "ncaab_market" / "feature_lab_261127" / "library.parquet"
SELECT_FOLDS = (2023, 2024)
CHECK_FOLDS = (2025, 2026)
ENSEMBLE_SIZES = (3, 5, 10)
SEED = 20261208
# Market numbers, served values (the served total leans on the line) and season-final rosters never enter.
BANNED = (
    "line",
    "open",
    "served",
    "n13",
    "src",
    "price",
    "market",
    "event",
    "season",
    "game",
    "start",
    "home",
    "away",
)


# ------------------------------------------------------------------------------------------------ data
def library_columns(market: str, ids: pd.Series) -> tuple[np.ndarray, list[str]]:
    lib = pd.read_parquet(LIBRARY)
    lib["event_id"] = lib["event_id"].astype(str)
    other = "total" if market == "spread" else "margin"
    cols = [
        c
        for c in lib.columns
        if not any(c.startswith(b) for b in BANNED)
        and "line" not in c
        and not c.endswith(f"_{other}")
        and pd.api.types.is_numeric_dtype(lib[c])
    ]
    joined = pd.DataFrame({"event_id": ids}).merge(lib[["event_id", *cols]], on="event_id", how="left")
    return joined[cols].to_numpy(float), cols


def load(market: str, max_season: int) -> dict[str, Any]:
    if market == "spread":
        df = sp.load_frame()
        df = df[df["season"] <= max_season].reset_index(drop=True)
        x = sp.matrix(df)
        base = df["v7_mean"].to_numpy(float)
        names = list(sp.V8_FEATURE_NAMES)
    else:
        df, _, alt = tv.load_frame()
        keep = (df["season"] <= max_season).to_numpy()
        df, x = df[keep].reset_index(drop=True), alt[keep]
        base = df["alt_anchor"].to_numpy(float)
        names = list(tv.V7_TOTAL_FEATURE_NAMES)
    lib, lib_names = library_columns(market, df["event_id"].astype(str))
    return {
        "market": market,
        "df": df,
        "x": x,
        "names": names,
        "base": base,
        "y": df["y"].to_numpy(float),
        "season": df["season"].to_numpy(),
        "n_min": df["n_min"].to_numpy(float),
        "lib": lib,
        "lib_names": lib_names,
    }


# ------------------------------------------------------------------------------------------------ variants
def grid(market: str) -> list[dict[str, Any]]:
    v: list[dict[str, Any]] = []

    def add(name: str, tier: str = "A", **kw: Any) -> None:
        v.append({"name": name, "tier": tier, **kw})

    for a in (25, 50, 100, 200, 250, 400, 800, 1600, 3200):
        for d in (1.0, 0.85, 0.7):
            add(f"ridge a{a} decay{d}", kind="ridge", alpha=a, decay=d)
    for a in (25, 100, 250, 800):
        for d in (1.0, 0.85):
            add(f"ridge-direct a{a} decay{d}", kind="ridge", alpha=a, decay=d, direct=True)
    for cap in (12, 16, 20, 25):
        for a in (100, 400):
            add(f"clip{cap} a{a}", kind="ridge", alpha=a, decay=0.85, clip=cap)
    for eps in (1.1, 1.35, 1.75):
        for a in (1.0, 30.0):
            add(f"huber e{eps} a{a}", kind="huber", eps=eps, alpha=a)
    for a in (0.01, 0.03, 0.1):
        for l1 in (0.2, 0.5, 1.0):
            add(f"enet a{a} l1{l1}", kind="enet", alpha=a, l1=l1)
    for depth in (2, 3):
        for lr in (0.02, 0.05):
            for it in (100, 250):
                add(f"hgb d{depth} lr{lr} n{it}", kind="hgb", depth=depth, lr=lr, n=it)
    for depth in (2, 3, 4):
        for it in (250, 500):
            add(f"xgb d{depth} n{it}", kind="xgb", depth=depth, lr=0.02, n=it)
    for leaf in (100, 300):
        add(f"forest leaf{leaf}", kind="forest", leaf=leaf)
        add(f"extratrees leaf{leaf}", kind="extra", leaf=leaf)
    for hidden, wd in (((16,), 3.0), ((32,), 10.0), ((16, 8), 10.0)):
        add(f"mlp {hidden} wd{wd}", kind="mlp", hidden=list(hidden), alpha=wd)
    for w in (0.25, 0.5, 1.0):
        for depth in (2, 3):
            add(f"ridge+boost w{w} d{depth}", kind="ridge_boost", alpha=250, decay=0.85, w=w, depth=depth)
    for drop in ("n8", "n7", "n1_,n2_,n3_,n4_", "rest,travel,n11", "v1,v2,v5", "early", "neut"):
        add(f"drop {drop}", kind="ridge", alpha=200, decay=0.85, drop=drop.split(","))
    for inter in ("early", "late", "base", "base2"):
        add(f"interact {inter}", kind="ridge", alpha=400, decay=0.85, interact=inter)
    for weight in ("early1.5", "early2", "late", "skip_openers"):
        add(f"weight {weight}", kind="ridge", alpha=200, decay=0.85, weight=weight)
    for i in range(20):
        kind = ("ridge", "ridge", "ridge", "xgb", "hgb")[i % 5]
        add(
            f"placebo {i}", tier="P", kind=kind, alpha=(100, 250, 800)[i % 3], decay=0.85, depth=2, lr=0.02,
            n=200, noise=10 + 5 * (i % 6), seed=SEED + i,
        )  # fmt: skip
    prefixes = (
        "v1",
        "v2",
        "v4",
        "v5",
        "v6t",
        "v7r",
        "v8",
        "v9",
        "n1_",
        "n2_",
        "n3_",
        "n4_",
        "n5",
        "n6",
        "n7",
    )
    for prefix in (*prefixes, "n8", "n9", "n10", "n11", "n12", "n15", "rest", "miss"):
        add(f"library +{prefix}", tier="B", kind="ridge", alpha=250, decay=0.85, lib=[prefix])
    for a in (400, 1600, 6400):
        add(f"library all a{a}", tier="B", kind="ridge", alpha=a, decay=0.85, lib=["*"])
    for kind in ("xgb", "hgb"):
        add(f"library all {kind}", tier="B", kind=kind, depth=2, lr=0.02, n=300, lib=["*"])
    return v


# ------------------------------------------------------------------------------------------------ fit
def design(data: dict[str, Any], v: dict[str, Any]) -> np.ndarray:
    x, names = data["x"], data["names"]
    if v.get("drop"):
        x = x[:, [i for i, n in enumerate(names) if not any(d in n for d in v["drop"])]]
    early = np.maximum(0.0, 1.0 - data["n_min"] / 10.0)
    inter = v.get("interact")
    if inter in ("early", "late"):
        w = early if inter == "early" else 1.0 - early
        x = np.column_stack([x, x * w[:, None]])
    elif inter == "base":
        x = np.column_stack([x, early * data["base"]])
    elif inter == "base2":
        centred = data["base"] - (0.0 if data["market"] == "spread" else 142.0)
        x = np.column_stack([x, centred, centred * np.abs(centred) / 20.0])
    if v.get("lib"):
        keep = [i for i, n in enumerate(data["lib_names"]) if v["lib"] == ["*"] or n.startswith(v["lib"][0])]
        x = np.column_stack([x, data["lib"][:, keep]])
    if v.get("noise"):
        rng = np.random.default_rng(v["seed"])
        pick = rng.choice(data["lib"].shape[1], size=v["noise"], replace=False)
        noise = data["lib"][:, pick].copy()
        for s in np.unique(data["season"]):
            m = np.flatnonzero(data["season"] == s)
            noise[m] = noise[rng.permutation(m)]
        x = np.column_stack([x, noise])
    return x


def standardise(
    tr: np.ndarray, te: np.ndarray, extra: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, ...]:
    """Median impute and scale on the training rows; trees and nets also see the base forecast and sample size."""
    tr, te = np.column_stack([tr, extra[0]]), np.column_stack([te, extra[1]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nan_to_num(np.nanmedian(tr, axis=0))
    tr, te = np.where(np.isnan(tr), med, tr), np.where(np.isnan(te), med, te)
    mean, sd = tr.mean(axis=0), tr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return np.clip((tr - mean) / sd, -8, 8), np.clip((te - mean) / sd, -8, 8)


def sample_weights(data: dict[str, Any], v: dict[str, Any], train: np.ndarray, season: int) -> np.ndarray:
    w = v.get("decay", 1.0) ** ((season - 1) - data["season"][train])
    n_min = data["n_min"][train]
    rule = v.get("weight")
    if rule in ("early1.5", "early2"):
        w = w * np.where(n_min < 8, float(rule[5:]), 1.0)
    elif rule == "late":
        w = w * np.where(n_min >= 8, 2.0, 1.0)
    elif rule == "skip_openers":
        w = w * (n_min >= 3)
    return np.asarray(w, dtype=float)


def predict_fold(
    data: dict[str, Any], v: dict[str, Any], x: np.ndarray, season: int
) -> tuple[np.ndarray, ...]:
    train, test = data["season"] < season, data["season"] == season
    base, y = data["base"], data["y"]
    w = sample_weights(data, v, train, season)
    direct = v.get("direct", False)
    offset = np.zeros(len(y)) if direct and data["market"] == "spread" else base
    target = (y - offset)[train]
    if v.get("clip"):
        target = np.clip(target, -v["clip"], v["clip"])
    if v["kind"] in ("ridge", "ridge_boost"):
        xr = np.column_stack([x, base]) if direct else x
        if data["market"] == "spread":
            # v8's own solver (no intercept, so a neutral-site swap flips the sign), weighted by row scaling.
            root = np.sqrt(w)[:, None]
            rms, coef = sp.fit_ridge(np.nan_to_num(xr[train]) * root, target * root[:, 0], v["alpha"])
            fit_part = (np.nan_to_num(xr) / rms) @ coef
        else:
            fit = tv.fit_ridge_imputer(xr[train], target, w, v["alpha"])
            fit_part = tv.ridge_predict(xr, fit)
        pred = offset + fit_part
        if v["kind"] == "ridge":
            return pred[test], test
        extra = (np.column_stack([base, data["n_min"]])[train], np.column_stack([base, data["n_min"]])[test])
        ztr, zte = standardise(x[train], x[test], extra)
        boost = HistGradientBoostingRegressor(
            max_depth=v["depth"], learning_rate=0.02, max_iter=200, min_samples_leaf=200, l2_regularization=5.0,
            early_stopping=False, random_state=SEED,
        )  # fmt: skip
        boost.fit(ztr, (y - pred)[train], sample_weight=w)
        return pred[test] + v["w"] * boost.predict(zte), test
    extra = (np.column_stack([base, data["n_min"]])[train], np.column_stack([base, data["n_min"]])[test])
    ztr, zte = standardise(x[train], x[test], extra)
    kind = v["kind"]
    if kind == "huber":
        model = HuberRegressor(epsilon=v["eps"], alpha=v["alpha"], max_iter=200)
    elif kind == "enet":
        model = ElasticNet(alpha=v["alpha"], l1_ratio=v["l1"], max_iter=5000)
    elif kind == "hgb":
        model = HistGradientBoostingRegressor(
            max_depth=v["depth"], learning_rate=v["lr"], max_iter=v["n"], min_samples_leaf=100,
            l2_regularization=5.0, early_stopping=False, random_state=SEED,
        )  # fmt: skip
    elif kind == "xgb":
        model = xgb.XGBRegressor(
            max_depth=v["depth"], learning_rate=v["lr"], n_estimators=v["n"], subsample=0.8, colsample_bytree=0.8,
            reg_lambda=10.0, min_child_weight=50, n_jobs=1, random_state=SEED,
        )  # fmt: skip
    elif kind in ("forest", "extra"):
        cls = RandomForestRegressor if kind == "forest" else ExtraTreesRegressor
        model = cls(
            n_estimators=100, min_samples_leaf=v["leaf"], max_features=0.4, n_jobs=1, random_state=SEED
        )
    else:
        model = MLPRegressor(
            hidden_layer_sizes=tuple(v["hidden"]), alpha=v["alpha"], max_iter=60, batch_size=512,
            early_stopping=False, random_state=SEED,
        )  # fmt: skip
        model.fit(ztr, target / 10.0)
        return offset[test] + 10.0 * model.predict(zte), test
    model.fit(ztr, target, sample_weight=w)
    return offset[test] + model.predict(zte), test


def oof(data: dict[str, Any], v: dict[str, Any], folds: tuple[int, ...]) -> np.ndarray:
    x = design(data, v)
    out = np.full(len(data["y"]), np.nan)
    for s in folds:
        pred, test = predict_fold(data, v, x, s)
        out[test] = pred
    if data["market"] == "total":  # v9's in-season league level, on top of every variant
        diag = json.loads(tv.DIAG_PATH.read_text(encoding="utf-8"))
        k = tv.tracker_k_by_season(diag["tracker"])
        dates = data["df"]["game_date"].to_numpy(str)
        resid = data["y"] - out
        for s in folds:
            m = data["season"] == s
            out[m] = out[m] + tv.tracker_levels(data["season"][m], dates[m], resid[m], k[s])
    return out


def control(data: dict[str, Any]) -> np.ndarray:
    """v9 without the line, computed by v9's own code."""
    if data["market"] == "spread":
        return sp.core_oof(data["df"], data["x"], sp.constant_alpha())
    full = tv.load_frame()
    diag = json.loads(tv.DIAG_PATH.read_text(encoding="utf-8"))
    mu = tv.market_free(
        full[0],
        full[1],
        full[2],
        prior_anchor=True,
        hgb=False,
        k_by_season=tv.tracker_k_by_season(diag["tracker"]),
    )
    return mu[(full[0]["season"] <= data["season"].max()).to_numpy()]


def rmse_on(data: dict[str, Any], pred: np.ndarray, folds: tuple[int, ...]) -> float:
    m = np.isin(data["season"], folds)
    return float(np.sqrt(np.mean((data["y"][m] - pred[m]) ** 2)))


# ------------------------------------------------------------------------------------------------ stages
def cmd_grid(_: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grids = {m: grid(m) for m in ("spread", "total")}
    (OUT / "grid.json").write_text(json.dumps(grids, indent=1), encoding="utf-8")
    counts = {m: {t: sum(v["tier"] == t for v in g) for t in "APB"} for m, g in grids.items()}
    PLAN.write_text(
        "# v10 search (operator 2026-12-08: improve v9 100 times). Written before any score.\n\n"
        f"Variants per market (A = inputs v9 already extracts, P = shuffled-noise placebo, B = library): {counts}\n\n"
        "- Rank: RMSE of the forecast without the line, folds 2023 and 2024 pooled. The search frame holds no later season.\n"
        "- Winner: the best tier A variant or tier A ensemble (mean of the best 3, 5 or 10; or greedy up to 10). One per\n"
        "  market, no second pick. Tier B is reported as leads only (no live extractor).\n"
        "- A winner that does not beat the best placebo on 2023-24 is labelled noise.\n"
        "- Check: the frozen winner once on folds 2025 and 2026 against v9, with a date-cluster interval, split by games\n"
        "  played under 8 and 8 or more. These seasons were read in earlier rounds, so this is development evidence.\n"
        "- Fold 2023 trains on 2022 alone, where prior-season player columns are empty.\n"
        "- Earlier candidate count: 18.\n",
        encoding="utf-8",
    )
    print(counts)


def cmd_search(_: argparse.Namespace) -> None:
    grids = json.loads((OUT / "grid.json").read_text(encoding="utf-8"))
    frozen = {}
    for market, variants in grids.items():
        data = load(market, max(SELECT_FOLDS))
        base_pred = control(data)
        base = rmse_on(data, base_pred, SELECT_FOLDS)
        by_fold = {s: rmse_on(data, base_pred, (s,)) for s in SELECT_FOLDS}
        if market == "spread" and not (
            abs(by_fold[2023] - 11.2604) < 5e-4 and abs(by_fold[2024] - 11.2537) < 5e-4
        ):
            raise AssertionError(f"spread pin failed: {by_fold}")
        preds: dict[str, np.ndarray] = {}
        rows = []
        for v in variants:
            t0 = time.time()
            preds[v["name"]] = oof(data, v, SELECT_FOLDS)
            score = rmse_on(data, preds[v["name"]], SELECT_FOLDS)
            rows.append({"name": v["name"], "tier": v["tier"], "rmse": score, "gain": base - score})
            print(
                f"[{market}] {len(rows):3d} {v['name']:34s} {score:.4f} {base - score:+.4f} {time.time() - t0:.1f}s",
                flush=True,
            )
        a = sorted((r for r in rows if r["tier"] == "A"), key=lambda r: r["rmse"])
        ensembles = {f"mean of best {k}": [r["name"] for r in a[:k]] for k in ENSEMBLE_SIZES}
        chosen: list[str] = []
        for _step in range(10):
            best = min(
                (r["name"] for r in a),
                key=lambda n: rmse_on(data, np.mean([preds[c] for c in [*chosen, n]], axis=0), SELECT_FOLDS),
            )
            chosen.append(best)
        ensembles["greedy 10"] = chosen
        for name, members in ensembles.items():
            score = rmse_on(data, np.mean([preds[m] for m in members], axis=0), SELECT_FOLDS)
            rows.append({"name": name, "tier": "A", "rmse": score, "gain": base - score, "members": members})
            print(f"[{market}] ensemble {name:20s} {score:.4f} {base - score:+.4f}", flush=True)
        winner = min((r for r in rows if r["tier"] == "A"), key=lambda r: r["rmse"])
        placebo = min((r for r in rows if r["tier"] == "P"), key=lambda r: r["rmse"])
        library = min((r for r in rows if r["tier"] == "B"), key=lambda r: r["rmse"])
        frozen[market] = {
            "control_rmse_2023_2024": base,
            "winner": winner,
            "members": winner.get("members", [winner["name"]]),
            "best_placebo": placebo,
            "best_library_lead": library,
            "beats_best_placebo": winner["rmse"] < placebo["rmse"],
            "variants_tried": len(rows),
        }
        (OUT / f"{market}_search.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        (OUT / "frozen.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
        print(json.dumps(frozen[market], indent=1), flush=True)


def scorer(market: str, dates: np.ndarray, y: np.ndarray, base: np.ndarray) -> Callable[..., dict[str, Any]]:
    """Paired accuracy of a forecast against v9 on the chosen rows."""

    def table(pred: np.ndarray, rows: np.ndarray) -> dict[str, Any]:
        boot = sp.paired_gains(dates[rows], y[rows], base[rows], pred[rows])
        out = {
            "n": int(rows.sum()),
            "v9_rmse": float(np.sqrt(np.mean((y - base)[rows] ** 2))),
            "new_rmse": float(np.sqrt(np.mean((y - pred)[rows] ** 2))),
            "rmse_gain": boot["rmse_gain"]["point"],
            "ci95": boot["rmse_gain"]["ci95"],
            "v9_mae": float(np.mean(np.abs(y - base)[rows])),
            "new_mae": float(np.mean(np.abs(y - pred)[rows])),
            "new_bias": float(np.mean((pred - y)[rows])),
        }
        if market == "spread":
            out["v9_winner_correct"] = float(np.mean((base > 0)[rows] == (y > 0)[rows]))
            out["new_winner_correct"] = float(np.mean((pred > 0)[rows] == (y > 0)[rows]))
        return out

    return table


def cmd_confirm(_: argparse.Namespace) -> None:
    marker = OUT / "confirm.json"
    if marker.exists():
        raise SystemExit("the 2025-2026 check was already read")
    frozen = json.loads((OUT / "frozen.json").read_text(encoding="utf-8"))
    grids = json.loads((OUT / "grid.json").read_text(encoding="utf-8"))
    result = {}
    for market, f in frozen.items():
        data = load(market, max(CHECK_FOLDS))
        by_name = {v["name"]: v for v in grids[market]}
        base = control(data)
        winner = np.mean([oof(data, by_name[m], CHECK_FOLDS) for m in f["members"]], axis=0)
        library = oof(data, by_name[f["best_library_lead"]["name"]], CHECK_FOLDS)
        y, season = data["y"], data["season"]
        dates = data["df"]["game_date"].to_numpy(str)

        table = scorer(market, dates, y, base)

        check = np.isin(season, CHECK_FOLDS)
        result[market] = {
            "winner": f["winner"]["name"],
            "all": table(winner, check),
            "2025": table(winner, season == 2025),
            "2026": table(winner, season == 2026),
            "under_8_games": table(winner, check & (data["n_min"] < 8)),
            "8_or_more": table(winner, check & (data["n_min"] >= 8)),
            "library_lead": {"name": f["best_library_lead"]["name"], **table(library, check)},
        }
    marker.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    warnings.simplefilter("ignore", ConvergenceWarning)
    stages = {"grid": cmd_grid, "search": cmd_search, "confirm": cmd_confirm}
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=stages)
    args = ap.parse_args()
    stages[args.stage](args)
