"""NCAAB overhaul: predict the result against the line (quick 261208-ovh, operator 2026-12-08).

``select`` loads seasons through 2025-26, picks one candidate per market on 2023-2025 and scores it on 2025-26.
``season`` then scores that frozen winner once on 2026-27 through 12-07. Rules are in the quick PLAN.md.
"""

from __future__ import annotations

import argparse
import json
import warnings
from typing import Any

import eval_spread_v9 as sp
import eval_total_v9 as tv
import eval_v10_round2 as r2
import numpy as np
import pandas as pd
import record_spread_v8_v9L_261208 as rec
import season_v10_261208 as season_mod
import xgboost as xgb
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

OUT = r2.REPO / "outputs" / "ncaab" / "overhaul_261208"
MARKET_DIR = r2.REPO / "data" / "research" / "ncaab_market"
LIBRARY = MARKET_DIR / "feature_lab_261127" / "library.parquet"
ESPN_LINES = (MARKET_DIR / "espn_lines.jsonl", r2.ESPN_2027_PATH)
SELECT_FOLDS = (2023, 2024, 2025)
CHECK_FOLD = 2026
PRICE = 0.524
MIN_BETS = 300
SEED = 20261208
REGRESSORS = ("ridge", "hgb", "xgb", "trees", "ens_reg")
CLASSIFIERS = ("logit", "hgb_clf", "ens_clf")
THRESHOLDS = {"reg": (0.0, 0.75, 1.5, 2.5), "clf": (0.0, 0.02, 0.04, 0.07)}


# ------------------------------------------------------------------------------------------------ line history
def ratings_fit(
    rows: list[tuple[int, int, float, float]], n: int, prior: np.ndarray, sign: float
) -> np.ndarray:
    """Team ratings plus one venue/level term, solved from lines. ``sign`` -1 for margins, +1 for totals."""
    a = np.zeros((len(rows), n + 1))
    b = np.empty(len(rows))
    for i, (h, w, line, venue) in enumerate(rows):
        a[i, h], a[i, w], a[i, n] = 1.0, sign, venue
        b[i] = line
    lam = np.r_[np.full(n, 2.0), 0.01]
    centre = np.r_[prior, 3.0 if sign < 0 else 0.0]
    return centre + np.linalg.solve(a.T @ a + np.diag(lam), a.T @ (b - a @ centre))


def line_history(games: pd.DataFrame, market: str) -> pd.DataFrame:
    """Per game, from strictly earlier dates only: the line-implied number and each team's misses against it.

    ``games`` needs event_id, season, game_date, home_team, away_team, neutral, line, result (NaN allowed).
    """
    sign = -1.0 if market == "spread" else 1.0
    teams = {t: i for i, t in enumerate(sorted({*games["home_team"], *games["away_team"]}))}
    n = len(teams)
    level = 0.0 if market == "spread" else 70.0  # half of an average total
    prior = np.full(n, level)
    out: dict[str, dict[str, float]] = {}
    for _, block in games.sort_values(["season", "game_date"]).groupby("season", sort=True):
        rows: list[tuple[int, int, float, float]] = []
        misses: dict[int, list[float]] = {}
        theta = np.r_[prior, 3.0 if market == "spread" else 0.0]
        for _, day in block.groupby("game_date", sort=True):
            if rows:
                theta = ratings_fit(rows, n, prior, sign)
            for g in day.itertuples():
                h, w = teams[g.home_team], teams[g.away_team]
                venue = 0.0 if g.neutral else 1.0
                feats = {"implied": theta[h] + sign * theta[w] + theta[n] * venue}
                for side, t in (("h", h), ("a", w)):
                    m = misses.get(t, [])
                    feats[f"miss_{side}"] = sum(m) / (len(m) + 5.0)
                    feats[f"last1_{side}"] = m[-1] if m else 0.0
                    feats[f"last3_{side}"] = float(np.mean(m[-3:])) if m else 0.0
                    feats[f"seen_{side}"] = float(len(m))
                out[g.event_id] = feats
            for g in day.itertuples():
                if np.isnan(g.line):
                    continue
                h, w = teams[g.home_team], teams[g.away_team]
                rows.append((h, w, g.line, 0.0 if g.neutral else 1.0))
                if not np.isnan(g.result):
                    miss = g.result - g.line
                    misses.setdefault(h, []).append(miss)
                    # A margin miss flips sign for the away team; a total miss is shared.
                    misses.setdefault(w, []).append(sign * miss)
        prior = level + 0.6 * (theta[:n] - level)
    return pd.DataFrame.from_dict(out, orient="index")


# ------------------------------------------------------------------------------------------------ frames
def scoreboard_names() -> dict[str, tuple[str, str]]:
    text = (MARKET_DIR / "scoreboard.jsonl").read_text(encoding="utf-8")
    days = (json.loads(row) for row in text.splitlines())
    return {str(e["event_id"]): (e["home_team"], e["away_team"]) for day in days for e in day["events"]}


def past_data(market: str) -> tuple[dict[str, Any], pd.DataFrame]:
    """Seasons 2022 to 2025-26: v9 inputs, walk-forward v9 forecast, closing and opening line."""
    if market == "spread":
        df, x = r2.spread_frame()
        v9, _ = r2.spread_control(df, x)
        base, line, opened = df["v7_mean"], df["line_spread_home"], df["open_spread_home"]
    else:
        parts = r2.total_parts()
        df, x, v9 = parts["df"], parts["x_alt"], parts["raw"]
        base, line, opened = df["alt_anchor"], df["line_total"], df["open_total"]
    lib = pd.read_parquet(LIBRARY, columns=["event_id", "home_team", "away_team"]).astype(str)
    meta = pd.DataFrame(
        {
            "event_id": df["event_id"].astype(str),
            "season": df["season"],
            "game_date": df["game_date"].astype(str),
            "neutral": df["neutral"].astype(bool),
            "line": line.to_numpy(float),
            "open": opened.to_numpy(float),
            "result": df["y"].to_numpy(float),
            "n_min": df["n_min"].to_numpy(float),
            "v9": v9,
            "base": base.to_numpy(float),
        }
    ).merge(lib, on="event_id", how="left", validate="one_to_one")
    gaps = meta["home_team"].isna()
    if gaps.any():  # a few unlined games are in the scoreboard archive but not the feature library
        names = scoreboard_names()
        for column, i in (("home_team", 0), ("away_team", 1)):
            meta.loc[gaps, column] = [names[e][i] for e in meta.loc[gaps, "event_id"]]
    return {"x": x}, meta


def espn_2027(market: str) -> pd.DataFrame:
    """Opening and closing ESPN numbers for this season, in the frames' sign (positive = home favoured)."""
    close_key, open_key, sign = (
        ("home_spread_line", "open_home_spread_line", -1.0)
        if market == "spread"
        else ("total_line", "open_total_line", 1.0)
    )
    rows: dict[str, tuple[float, float]] = {}
    for path in ESPN_LINES:
        for text in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(text)
            picked = record.get("selected") or {}
            if record.get("season_year") != 2027:
                continue
            close, opened = picked.get(close_key), picked.get(open_key)
            rows[str(record["event_id"])] = (
                np.nan if close is None else sign * close,
                np.nan if opened is None else sign * opened,
            )
    return pd.DataFrame.from_dict(rows, orient="index", columns=["espn_line", "open"])


def now_data(market: str) -> tuple[np.ndarray, pd.DataFrame]:
    """This season's games: the ledger line where one exists, and v9's stored forecast."""
    if market == "spread":
        data, pred = season_mod.spread_data()
        meta = pred[["event_id", "game_date", "home_team", "away_team", "neutral", "n_min", "line"]].copy()
        meta["result"] = pred["margin"].to_numpy(float)
        meta["v9"] = pred["v9_raw"].to_numpy(float)
    else:
        data, now = season_mod.total_data()
        games, stats = tv.season_2027()
        wanted = set(now["event_id"])
        names = {
            g.event_id: (
                g.home_team,
                g.away_team,
                bool(getattr(stats.get(g.event_id), "neutral_site", False)),
            )
            for g in games
            if g.event_id in wanted
        }
        meta = now[["event_id", "game_date", "n_min"]].copy()
        meta["home_team"], meta["away_team"], meta["neutral"] = zip(
            *[names[e] for e in meta["event_id"]], strict=True
        )
        meta["result"] = now["total"].to_numpy(float)
        stored = pd.read_parquet(tv.OUT / "compare_inputs" / "frame_a.parquet")[
            ["event_id", "line", "v9_raw"]
        ]
        stored = stored.assign(event_id=stored["event_id"].astype(str)).rename(columns={"v9_raw": "v9"})
        meta = meta.merge(stored, on="event_id", how="left", validate="one_to_one")
    rows = len(meta)
    meta["event_id"] = meta["event_id"].astype(str)
    meta = meta.join(espn_2027(market), on="event_id")
    meta["season"], meta["base"] = 2027, data["base"][-rows:]
    return data["x"][-rows:], meta.reset_index(drop=True)


def design(market: str, with_2027: bool) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Meta rows, the line-only inputs and the full inputs."""
    data, meta = past_data(market)
    x = data["x"]
    meta["bet_line"] = meta["line"]
    history = meta
    if with_2027:
        x_now, now = now_data(market)
        now["bet_line"] = now["line"]
        hist_now = now.assign(line=now["line"].fillna(now["espn_line"]))
        meta = pd.concat([meta, now], ignore_index=True)
        history = pd.concat([history, hist_now], ignore_index=True)
        x = np.vstack([x, x_now])
    lines = line_history(history, market).reindex(meta["event_id"]).reset_index(drop=True)
    line = meta["bet_line"].to_numpy(float)
    extra = np.column_stack(
        [
            line,
            np.abs(line),
            meta["open"].to_numpy(float),
            line - meta["open"].to_numpy(float),
            lines["implied"].to_numpy(float) - line,
            lines.drop(columns="implied").to_numpy(float),
            meta["v9"].to_numpy(float) - line,
            meta["base"].to_numpy(float) - line,
            meta["n_min"].to_numpy(float),
            meta["neutral"].to_numpy(float),
        ]
    )
    return meta, extra, np.column_stack([extra, x])


# ------------------------------------------------------------------------------------------------ learners
def clean(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median fill and standardise from the training rows only."""
    mid = np.nan_to_num(np.nanmedian(train, axis=0))
    a, b = np.where(np.isnan(train), mid, train), np.where(np.isnan(test), mid, test)
    mean, sd = a.mean(axis=0), a.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return np.clip((a - mean) / sd, -8, 8), np.clip((b - mean) / sd, -8, 8)


def predict(x: np.ndarray, resid: np.ndarray, train: np.ndarray, test: np.ndarray) -> dict[str, np.ndarray]:
    """Regressors return predicted (result - line); classifiers return P(above the line) - 0.5."""
    a, b = clean(x[train], x[test])
    r = resid[train]
    clipped = np.clip(r, -25, 25)
    out = {
        "ridge": Ridge(alpha=1000.0).fit(a, clipped).predict(b),
        "hgb": HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.015,
            max_iter=250,
            min_samples_leaf=300,
            l2_regularization=5.0,
            random_state=SEED,
        )
        .fit(a, clipped)
        .predict(b),
        "xgb": xgb.XGBRegressor(
            max_depth=2,
            learning_rate=0.015,
            n_estimators=300,
            min_child_weight=200,
            reg_lambda=20.0,
            subsample=0.7,
            colsample_bytree=0.5,
            random_state=SEED,
            n_jobs=1,
        )
        .fit(a, clipped)
        .predict(b),
        "trees": ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=200, max_features=0.4, random_state=SEED, n_jobs=1
        )
        .fit(a, clipped)
        .predict(b),
    }
    out["ens_reg"] = np.mean([out[k] for k in ("ridge", "hgb", "xgb", "trees")], axis=0)
    decided = r != 0
    above = (r[decided] > 0).astype(int)
    out["logit"] = (
        LogisticRegression(C=0.002, max_iter=2000).fit(a[decided], above).predict_proba(b)[:, 1] - 0.5
    )
    out["hgb_clf"] = (
        HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.015,
            max_iter=200,
            min_samples_leaf=300,
            l2_regularization=5.0,
            random_state=SEED,
        )
        .fit(a[decided], above)
        .predict_proba(b)[:, 1]
        - 0.5
    )
    out["ens_clf"] = (out["logit"] + out["hgb_clf"]) / 2.0
    return out


def walk(meta: pd.DataFrame, x: np.ndarray, folds: tuple[int, ...]) -> dict[str, np.ndarray]:
    season = meta["season"].to_numpy()
    resid = (meta["result"] - meta["bet_line"]).to_numpy(float)
    known = ~np.isnan(resid)
    out = {name: np.full(len(meta), np.nan) for name in (*REGRESSORS, *CLASSIFIERS)}
    for s in folds:
        train, test = known & (season < s), known & (season == s)
        for name, values in predict(x, resid, train, test).items():
            out[name][test] = values
    return out


# ------------------------------------------------------------------------------------------------ scoring
def units(meta: pd.DataFrame, signal: np.ndarray, threshold: float, mask: np.ndarray) -> dict[str, Any]:
    resid = (meta["result"] - meta["bet_line"]).to_numpy(float)
    bet = mask & ~np.isnan(signal) & (np.abs(signal) >= threshold) & ~np.isnan(resid)
    push = resid == 0
    won = ((signal > 0) == (resid > 0)) & ~push
    pnl = np.where(push, 0.0, np.where(won, (1.0 - PRICE) / PRICE, -1.0))[bet]
    out = {
        "bets": int(bet.sum()),
        "wins": int(won[bet].sum()),
        "losses": int((~won & ~push)[bet].sum()),
        "units": float(pnl.sum()),
        "roi": float(pnl.sum() / max(bet.sum(), 1)),
        "units_ci95": [0.0, 0.0],
    }
    if bet.any():
        per_day = pd.Series(pnl).groupby(meta["game_date"].to_numpy(str)[bet]).sum().to_numpy()
        rng = np.random.default_rng(SEED)
        totals = per_day[rng.integers(0, len(per_day), (4000, len(per_day)))].sum(axis=1)
        out["units_ci95"] = [float(v) for v in np.percentile(totals, [2.5, 97.5])]
    return out


def select(market: str) -> dict[str, Any]:
    meta, extra, full = design(market, with_2027=False)
    season = meta["season"].to_numpy()
    pool = np.isin(season, SELECT_FOLDS)
    table, signals = [], {}
    for set_name, x in (("line", extra), ("all", full)):
        preds = walk(meta, x, (*SELECT_FOLDS, CHECK_FOLD))
        for name, signal in preds.items():
            kind = "reg" if name in REGRESSORS else "clf"
            signals[set_name, name] = signal
            for threshold in THRESHOLDS[kind]:
                score = units(meta, signal, threshold, pool)
                table.append({"inputs": set_name, "learner": name, "threshold": threshold, **score})
        print(market, set_name, "done", flush=True)
    eligible = [row for row in table if row["bets"] >= MIN_BETS]
    best = max(eligible, key=lambda row: row["units"])
    signal = signals[best["inputs"], best["learner"]]
    return {
        "winner": {k: best[k] for k in ("inputs", "learner", "threshold")},
        "candidates": len(table),
        "candidates_with_positive_units": sum(row["units"] > 0 for row in eligible),
        "selection_2023_2025": best,
        "selection_by_season": {
            str(s): units(meta, signal, best["threshold"], season == s) for s in SELECT_FOLDS
        },
        "check_2025_26": units(meta, signal, best["threshold"], season == CHECK_FOLD),
        "table": table,
    }


def score_season(market: str, winner: dict[str, Any]) -> dict[str, Any]:
    meta, extra, full = design(market, with_2027=True)
    signal = walk(meta, extra if winner["inputs"] == "line" else full, (2027,))[winner["learner"]]
    now = meta["season"].to_numpy() == 2027
    lined = now & meta["bet_line"].notna().to_numpy()
    out = {"overhaul": units(meta, signal, winner["threshold"], now), "lined_games": int(lined.sum())}
    v9_gap = (meta["v9"] - meta["bet_line"]).to_numpy(float)
    out["v9_every_game"] = units(meta, v9_gap, 0.0, now)
    out["overhaul_every_game"] = units(meta, signal, 0.0, now)
    if market != "spread":
        return out
    # Real money-line view: the games whose stored price was an executable ask.
    games = meta[lined].assign(signal=signal[lined]).rename(columns={"bet_line": "ledger_line"})
    games = games.drop(columns="line").rename(columns={"ledger_line": "line"})
    priced = games.merge(rec.chosen_prices(games, rec.BOOK_GAP), on="event_id").reset_index(drop=True)
    real = priced[priced["pick_id"].isin(rec.executable_ids(list(priced["pick_id"])))]
    pred = rec.load().set_index("event_id")
    resid = (real["result"] - real["line"]).to_numpy(float)
    chosen = {
        "overhaul": (
            real["signal"].to_numpy(float),
            np.abs(real["signal"].to_numpy(float)) >= winner["threshold"],
        ),
        "overhaul_every_game": (real["signal"].to_numpy(float), np.ones(len(real), dtype=bool)),
        "v8_every_game": (
            pred.loc[real["event_id"], "v8_raw"].to_numpy(float) - real["line"].to_numpy(float),
            np.ones(len(real), dtype=bool),
        ),
    }
    asks = {}
    for label, (side, bet) in chosen.items():
        home = side > 0
        ask = np.where(home, real["ask_home"], real["ask_away"])
        push = resid == 0
        won = (home == (resid > 0)) & ~push
        pnl = np.where(push, 0.0, np.where(won, (1.0 - ask) / ask, -1.0))
        fee = np.array([rec.taker_fee_per_share(a) / a for a in ask])
        asks[label] = {
            "bets": int(bet.sum()),
            "wins": int(won[bet].sum()),
            "losses": int((~won & ~push)[bet].sum()),
            "units": float(pnl[bet].sum()),
            "units_after_fee": float((pnl - fee)[bet].sum()),
        }
    out["real_asks"] = asks
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "season"))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{stage}.json"
    if target.exists():
        raise SystemExit(f"{target.name} exists; this stage is run once")
    if stage == "select":
        result = {market: select(market) for market in ("spread", "total")}
        shown = {m: {k: v for k, v in r.items() if k != "table"} for m, r in result.items()}
    else:
        frozen = json.loads((OUT / "select.json").read_text(encoding="utf-8"))
        result = {market: score_season(market, frozen[market]["winner"]) for market in ("spread", "total")}
        shown = result
    sp.write_json(target, result)
    print(json.dumps(shown, indent=1))


if __name__ == "__main__":
    main()
