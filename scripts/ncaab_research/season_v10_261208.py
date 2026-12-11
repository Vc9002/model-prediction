"""The frozen v10 winners on 2026-27 games through 12-07, once. Operator 2026-12-08: "improve v9 100 times".

Nothing here chose anything: the winners were frozen on 2023-24. These games were already read for v8 and v9, and
1,621 of them cannot resolve a gain this small, so this reads direction and breakage only. No total bias, mean
prediction or v6 figure is computed (they belong to tests that are still waiting).
"""

from __future__ import annotations

import json
import warnings

import eval_spread_v9 as sp
import eval_total_v9 as tv
import numpy as np
import pandas as pd
import record_spread_v8_v9L_261208 as rec
import sealed_guard
import search_v10_261208 as search
from sklearn.exceptions import ConvergenceWarning

MARKER = "ncaab_v10_search_season_261208"
SPREAD_V9 = {"name": "control", "kind": "ridge", "alpha": 200, "decay": 1.0}
TOTAL_V9 = {"name": "control", "kind": "ridge", "alpha": 250, "decay": 0.85}
LINE_WEIGHT = {"spread": 0.203, "total": 0.172}


def members(market: str) -> list[dict]:
    frozen = json.loads((search.OUT / "frozen.json").read_text(encoding="utf-8"))
    grid = {v["name"]: v for v in json.loads((search.OUT / "grid.json").read_text(encoding="utf-8"))[market]}
    return [grid[name] for name in frozen[market]["members"]]


def spread_data() -> tuple[dict, pd.DataFrame]:
    pred = rec.load()
    games_26, stats_26 = sp.v8ev._load_season_2026_raw_games()
    games_27, stats_27 = sp.season_2027()
    neutral = {eid: bool(s.neutral_site) for eid, s in stats_27.items()}
    source = json.loads(sp.BUILD_PATH.read_text(encoding="utf-8"))["history_source"]
    model = sp.replay_model({**stats_26, **stats_27})
    feats, v7 = sp.extract_2027(model, [*games_26, *games_27], sp._upcoming(games_27, neutral), source)
    pred = pred[pred["event_id"].isin(feats)].reset_index(drop=True)
    past = sp.load_frame()
    x = np.vstack([sp.matrix(past), np.vstack([feats[e] for e in pred["event_id"]])])
    data = {
        "market": "spread",
        "x": x,
        "names": list(sp.V8_FEATURE_NAMES),
        "base": np.concatenate([past["v7_mean"], [v7[e].mean for e in pred["event_id"]]]).astype(float),
        "y": np.concatenate([past["y"], pred["margin"]]).astype(float),
        "season": np.concatenate([past["season"], np.full(len(pred), 2027)]),
        "n_min": np.concatenate([past["n_min"], pred["n_min"]]).astype(float),
    }
    return data, pred


def total_data() -> tuple[dict, pd.DataFrame]:
    past, _, alt = tv.load_frame()
    games_26, stats_26 = tv.season_2026()
    games_27, stats_27 = tv.season_2027()
    games_27 = [g for g in games_27 if tv.lc.et_day(g.event_start_utc) < sp.THROUGH_DAY_EXCLUSIVE]
    stats = {**stats_26, **stats_27}
    model = tv.ncaab_total_v9_model(**tv.extractor_kwargs())
    tv.prime_feeds(model.feeds, stats, with_2027=True)
    packs = model.extract_features(games_26 + games_27, tv.upcoming_for(games_27, stats))
    games = sorted(
        (g for g in games_27 if g.event_id in packs), key=lambda g: (g.event_start_utc, g.event_id)
    )
    now = pd.DataFrame(
        {
            "event_id": [g.event_id for g in games],
            "game_date": [tv.lc.et_day(g.event_start_utc) for g in games],
            "total": [float(g.home_score + g.away_score) for g in games],
            "base": [packs[g.event_id][0] for g in games],
            "n_min": [packs[g.event_id][4] for g in games],
        }
    )
    data = {
        "market": "total",
        "x": np.vstack([alt, np.vstack([packs[e][1] for e in now["event_id"]])]),
        "names": list(tv.V7_TOTAL_FEATURE_NAMES),
        "base": np.concatenate([past["alt_anchor"], now["base"]]).astype(float),
        "y": np.concatenate([past["y"], now["total"]]).astype(float),
        "season": np.concatenate([past["season"], np.full(len(now), 2027)]),
        "n_min": np.concatenate([past["n_min"], now["n_min"]]).astype(float),
    }
    return data, now


def forecast(data: dict, variant: dict, now: pd.DataFrame) -> np.ndarray:
    pred, _ = search.predict_fold(data, variant, search.design(data, variant), 2027)
    if data["market"] == "total":  # v9's league level from this season's earlier days, with its final k
        k = float(json.loads(tv.DIAG_PATH.read_text(encoding="utf-8"))["tracker"]["final_k"])
        season = np.full(len(now), 2027)
        resid = now["total"].to_numpy(float) - pred
        pred = pred + tv.tracker_levels(season, now["game_date"].to_numpy(str), resid, k)
    return pred


def accuracy(dates: np.ndarray, y: np.ndarray, old: np.ndarray, new: np.ndarray, winner: bool) -> dict:
    boot = sp.paired_gains(dates, y, old, new)
    out = {
        "n": len(y),
        "v9_rmse": float(np.sqrt(np.mean((y - old) ** 2))),
        "v10_rmse": float(np.sqrt(np.mean((y - new) ** 2))),
        "rmse_gain": boot["rmse_gain"]["point"],
        "ci95": boot["rmse_gain"]["ci95"],
        "v9_mae": float(np.mean(np.abs(y - old))),
        "v10_mae": float(np.mean(np.abs(y - new))),
    }
    if winner:
        out["v9_winner_correct"] = float(np.mean((old > 0) == (y > 0)))
        out["v10_winner_correct"] = float(np.mean((new > 0) == (y > 0)))
    return out


def spread() -> dict:
    data, pred = spread_data()
    old = forecast(data, SPREAD_V9, pred)
    new = np.mean([forecast(data, v, pred) for v in members("spread")], axis=0)
    y, dates = pred["margin"].to_numpy(float), pred["game_date"].to_numpy(str)
    line = pred["line"].to_numpy(float)
    lined = ~np.isnan(line)
    w = LINE_WEIGHT["spread"]
    out = {
        "reproduction_of_stored_v9_max_abs_diff": float(np.max(np.abs(old - pred["v9_raw"].to_numpy(float)))),
        "without_line": accuracy(dates, y, old, new, winner=True),
        "with_line": accuracy(
            dates[lined],
            y[lined],
            (line + w * (old - line))[lined],
            (line + w * (new - line))[lined],
            winner=True,
        ),
    }
    frame = pred.assign(v10=new, v9=old)[lined]
    priced = frame.merge(rec.chosen_prices(frame, rec.BOOK_GAP), on="event_id").reset_index(drop=True)
    real = priced[priced["pick_id"].isin(rec.executable_ids(list(priced["pick_id"])))]
    picks = {}
    for label, column in (("v8", "v8_raw"), ("v9", "v9"), ("v10", "v10")):
        won = (frame[column] > frame["line"]) == (frame["margin"] > frame["line"])
        home = real[column] > real["line"]
        hit = home == (real["margin"] > real["line"])
        ask = np.where(home, real["ask_home"], real["ask_away"])
        pnl = np.where(hit, (1.0 - ask) / ask, -1.0)
        picks[label] = {
            "wins": int(won.sum()),
            "losses": int((~won).sum()),
            "priced_games": len(real),
            "priced_wins": int(hit.sum()),
            "priced_pnl": float(pnl.sum()),
            "priced_pnl_after_fee": float(pnl.sum() - sum(rec.taker_fee_per_share(a) / a for a in ask)),
        }
    split = (frame["v10"] > frame["line"]) != (frame["v8_raw"] > frame["line"])
    v10_right = ((frame["v10"] > frame["line"]) == (frame["margin"] > frame["line"]))[split]
    out["against_the_line"] = picks
    out["v10_vs_v8_disagreements"] = {"games": int(split.sum()), "v10_right": int(v10_right.sum())}
    return out


def total() -> dict:
    data, now = total_data()
    old = forecast(data, TOTAL_V9, now)
    new = np.mean([forecast(data, v, now) for v in members("total")], axis=0)
    y, dates = now["total"].to_numpy(float), now["game_date"].to_numpy(str)
    stored = pd.read_parquet(tv.OUT / "compare_inputs" / "frame_a.parquet")[["event_id", "line", "v9_raw"]]
    index = pd.DataFrame({"event_id": now["event_id"], "row": np.arange(len(now))})
    joined = stored.assign(event_id=stored["event_id"].astype(str)).merge(index, on="event_id")
    rows, line = joined["row"].to_numpy(), joined["line"].to_numpy(float)
    w = LINE_WEIGHT["total"]
    over = y[rows] > line
    decided = y[rows] != line
    return {
        "reproduction_of_stored_v9_max_abs_diff": float(
            np.max(np.abs(old[rows] - joined["v9_raw"].to_numpy(float)))
        ),
        "without_line": accuracy(dates, y, old, new, winner=False),
        "with_line": accuracy(
            dates[rows], y[rows], line + w * (old[rows] - line), line + w * (new[rows] - line), winner=False
        ),
        "over_under_record": {
            label: {
                "wins": int(((mean[rows] > line) == over)[decided].sum()),
                "losses": int(((mean[rows] > line) != over)[decided].sum()),
            }
            for label, mean in (("v9", old), ("v10", new))
        },
    }


def main() -> None:
    warnings.simplefilter("ignore", ConvergenceWarning)
    result_path = search.OUT / "season_2026_27.json"
    if result_path.exists():
        raise SystemExit("already read")
    (search.OUT / "SEASON_ADDENDUM_261208.md").write_text(
        '# 2026-27 read of the v10 search winners\n\nOperator: "improve v9 100 time.s no excuses do it". Winners frozen on'
        " 2023-24, checked on 2025 and 2026, then read once here on games through 12-07: v10 against v9 (and v8 picks"
        " for spread). Direction and breakage only. Withheld as before: v6 figures, total bias and mean predictions,"
        " tip-time splits. These games were already seen for v8 and v9, so v10 cannot be a clean sealed candidate.\n",
        encoding="utf-8",
    )
    sealed_guard.claim(
        search.r2.REPO, MARKER, {"frozen": (search.OUT / "frozen.json").read_text(encoding="utf-8")}
    )
    result = {"spread": spread(), "total": total()}
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
