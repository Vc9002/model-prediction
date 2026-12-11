"""Own NBA margin and total forecasts against final scores (outputs/nba/score_v1/PREREG.md).

Research only: reads cached datasets and writes under outputs/nba/score_v1.

    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/score_v1/run_study.py
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts" / "nba_research"), str(REPO / "scripts" / "nba_v10")]

OUT = REPO / "outputs" / "nba" / "score_v1"
# Row dates are ET game days. The sealed A2 cohort starts 2026-12-04T00:00Z, which is the evening of 12-03 ET,
# so the whole ET day 12-03 is left out.
FIT_END, CHOOSE_END, SEASON_START, SEALED = "2025-11-03", "2026-02-23", "2026-07-01", "2026-12-03"
ALPHAS = (1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)


def split_of(day: str) -> str | None:
    if day < FIT_END:
        return "fit"
    if day < CHOOSE_END:
        return "choose"
    if day < SEASON_START:
        return "late2526"
    return "s27" if day < SEALED else None


def metrics(pred: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    err = pred - actual
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }


def interval(diff: np.ndarray, days: list[str], draws: int = 5000) -> list[float]:
    """Mean paired difference with a 95% interval, resampling whole game dates."""
    names, index = np.unique(days, return_inverse=True)
    sums = np.bincount(index, weights=diff)
    counts = np.bincount(index).astype(float)
    pick = np.random.default_rng(20261207).integers(0, len(names), size=(draws, len(names)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(diff.mean()), 3), round(float(lo), 3), round(float(hi), 3)]


def fit_ridge(x: np.ndarray, y: np.ndarray) -> tuple[StandardScaler, Ridge, float]:
    folds = list(TimeSeriesSplit(5).split(x))

    def cv_error(alpha: float) -> float:
        errors = []
        for tr, te in folds:
            scaler = StandardScaler().fit(x[tr])
            model = Ridge(alpha=alpha).fit(scaler.transform(x[tr]), y[tr])
            errors.append(np.mean((model.predict(scaler.transform(x[te])) - y[te]) ** 2))
        return float(np.mean(errors))

    alpha = min(ALPHAS, key=cv_error)
    scaler = StandardScaler().fit(x)
    return scaler, Ridge(alpha=alpha).fit(scaler.transform(x), y), alpha


def study(name: str, rows: list[dict], names: list[str], offset_key: str | None) -> dict:
    """``rows``: dicts with split, x, actual, player, offset, line (line may be None)."""
    rows = [r for r in rows if r["split"]]
    # date order, so the penalty folds are chronological
    fit = sorted((r for r in rows if r["split"] == "fit"), key=lambda r: r["date"])
    x = np.array([r["x"] for r in fit], dtype=float)
    fill = np.nanmedian(x, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)

    def matrix(sub: list[dict]) -> np.ndarray:
        m = np.array([r["x"] for r in sub], dtype=float)
        return np.where(np.isfinite(m), m, fill)

    x = matrix(fit)
    y = np.array([r["actual"] - r["offset"] for r in fit])
    scaler, ridge, alpha = fit_ridge(x, y)
    hgbr = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=40, random_state=7
    ).fit(x, y)

    def predict(sub: list[dict]) -> dict[str, np.ndarray]:
        m = matrix(sub)
        off = np.array([r["offset"] for r in sub])
        a = ridge.predict(scaler.transform(m)) + off
        b = hgbr.predict(m) + off
        player = np.array([r["player"] if r["player"] is not None else np.nan for r in sub], dtype=float)
        rh = (a + b) / 2.0
        return {
            "ridge": a,
            "hgbr": b,
            "mean_rh": rh,
            # a game with no player projection falls back to the two fitted models
            "mean_rhp": np.where(np.isfinite(player), (a + b + player) / 3.0, rh),
            "player_now": player,
        }

    report: dict = {"target": name, "features": len(names), "offset": offset_key, "ridge_alpha": alpha}
    choose = [r for r in rows if r["split"] == "choose"]
    pc = predict(choose)
    actual_c = np.array([r["actual"] for r in choose])
    candidates = ("ridge", "hgbr", "mean_rh", "mean_rhp")
    winner = min(candidates, key=lambda k: np.mean(np.abs(pc[k] - actual_c)))
    report["winner"] = winner
    report["choose_candidates_mae"] = {k: metrics(pc[k], actual_c)["mae"] for k in candidates}

    for split in ("choose", "late2526", "s27"):
        sub = [r for r in rows if r["split"] == split and r["line"] is not None]
        has_player = [r for r in sub if r["player"] is not None]
        # same games for every forecast; the player layer has no fitted rows for late 2025-26
        if has_player:
            sub = has_player
        if not sub:
            continue
        p = predict(sub)
        actual = np.array([r["actual"] for r in sub])
        line = np.array([r["line"] for r in sub])
        days = [r["date"] for r in sub]
        new_err = np.abs(p[winner] - actual)
        line_err = np.abs(line - actual)
        report[split] = {
            "n": len(sub),
            "winner_includes_player_here": bool(has_player) and winner == "mean_rhp",
            "new": metrics(p[winner], actual),
            "line": metrics(line, actual),
            "mae_new_minus_line": interval(new_err - line_err, days),
            "gap_by_group": groups(sub, p[winner], line, actual),
        }
        if has_player:
            report[split]["player_now"] = metrics(p["player_now"], actual)
            report[split]["mae_new_minus_player"] = interval(new_err - np.abs(p["player_now"] - actual), days)
        d = p[winner] - line
        if split == "choose":
            # fitted on these games, so no blend error is reported for this window
            report["blend_weight_on_choose"] = float(np.dot(d, actual - line) / np.dot(d, d))
        else:
            blended = line + report["blend_weight_on_choose"] * d
            report[split]["mae_blend_minus_line"] = interval(np.abs(blended - actual) - line_err, days)

    with (OUT / f"frozen_{name}.pkl").open("wb") as handle:
        pickle.dump(
            {"names": names, "fill": fill, "scaler": scaler, "ridge": ridge, "hgbr": hgbr, "winner": winner},
            handle,
        )
    return report


def groups(sub: list[dict], new: np.ndarray, line: np.ndarray, actual: np.ndarray) -> dict:
    """Our error minus the line's, by situation: where the gap comes from."""
    gap = np.abs(new - actual) - np.abs(line - actual)
    out = {}
    for label, key in (("injury_effect", "injury"), ("season_part", "season"), ("back_to_back", "b2b")):
        values = np.array([r[key] for r in sub], dtype=float)
        if key == "injury":
            cut = np.nanmedian(np.abs(values))
            masks = {"small": np.abs(values) <= cut, "large": np.abs(values) > cut}
        elif key == "season":
            masks = {"first_25_games": values < 1.0, "later": values >= 1.0}
        else:
            masks = {"none": values == 0, "either_team": values > 0}
        out[label] = {k: [int(m.sum()), round(float(gap[m].mean()), 3)] for k, m in masks.items() if m.sum()}
    return out


def load_lines() -> tuple[dict, dict[str, float], dict[str, float]]:
    with (REPO / "outputs" / "nba" / "ml_v13" / "dataset_cache.pkl").open("rb") as handle:
        data = pickle.load(handle)
    spread: dict[str, float] = {}
    total: dict[str, float] = {}
    for r in data["rows"]:
        hist = r["market"].get("hist") or {}
        live = r["market"].get("live") or {}
        for key, field, store in (
            ("close_spread", "espn_spread", spread),
            ("close_total", "espn_total", total),
        ):
            value = hist.get(key) if hist.get(key) is not None else live.get(field)
            if value is not None:
                store[str(r["event_id"])] = float(value)
    return data, spread, total


def season_lines(spread: dict[str, float], total: dict[str, float]) -> None:
    """2026-27 lines on the same footing as history: the archived close, else the latest pre-tip capture."""
    from total_v12.run_study import _load_2026_27_total_lines

    cache = json.loads(
        (REPO / "outputs" / "nba" / "total_v14" / "dataset_cache.json").read_text(encoding="utf-8")
    )
    ids = {r["event_id"] for r in cache["s27_rows"]}
    for eid, row in _load_2026_27_total_lines(Path("E:/model-prediction-runtime"), ids).items():
        if row["source"] == "espn_pretip_consensus":
            total[eid] = float(row["anchor_total"])
        else:
            total.pop(eid, None)
    with (REPO / "outputs" / "nba" / "spread_c9_c10" / "replay_rows.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["anchor_line"] and row["espn_source"] == "espn_pretip_consensus":
                spread[row["event_id"]] = float(row["anchor_line"])
            else:
                spread.pop(row["event_id"], None)
    with (REPO / "data" / "research" / "nba_v10" / "espn_odds" / "espn_lines.jsonl").open(
        encoding="utf-8"
    ) as handle:
        for raw in handle:
            row = json.loads(raw)
            if str(row.get("event_start_utc"))[:10] < "2026-07-01":
                continue
            selected = row.get("selected") or {}
            if selected.get("close_home_spread") is not None:
                spread[str(row["event_id"])] = -float(selected["close_home_spread"])
            if selected.get("close_total") is not None:
                total[str(row["event_id"])] = float(selected["close_total"])


def player_margins() -> dict[str, float]:
    """The fitted nba-player-v10 margin (its own coefficients), not the raw strength gap in ``pure``."""
    from model_prediction.models.nba_player_v10 import margin_design

    artifact = json.loads(
        (REPO / "config" / "models" / "research" / "nba-player-v10.json").read_text(encoding="utf-8")
    )
    coef = artifact["coefficients"]["avail"]["margin"]
    beta = np.array([coef[k] for k in ("home_court", "strength_diff", "b2b_diff", "three_in_four_diff")])
    out: dict[str, float] = {}
    with (REPO / "data" / "research" / "nba_v10" / "player" / "features.jsonl").open(
        encoding="utf-8"
    ) as handle:
        for raw in handle:
            row = json.loads(raw)
            design = margin_design(row, "avail")
            if design is not None:
                out[str(row["event_id"])] = float(design @ beta)
    with (REPO / "outputs" / "nba" / "spread_c9_c10" / "replay_rows.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["v10_avail"]:
                out[row["event_id"]] = float(row["v10_avail"])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data, spread, total = load_lines()
    season_lines(spread, total)
    player = player_margins()

    names = sorted(data["rows"][-1]["pure"])
    margin_rows = []
    context: dict[str, dict] = {}
    for r in data["rows"]:
        pure = r["pure"]
        eid = str(r["event_id"])
        ctx = {
            "injury": float(pure.get("inj_delta_m") or 0.0),
            "season": float(pure.get("sea_progress") or 0.0),
            "b2b": float(pure.get("b2b_h") or 0.0) + float(pure.get("b2b_a") or 0.0),
        }
        context[eid] = ctx
        margin_rows.append(
            {
                "split": split_of(r["date"]),
                "date": r["date"],
                "x": [float(pure[n]) if pure.get(n) is not None else np.nan for n in names],
                "actual": float(r["margin"]),
                "player": player.get(eid),
                "offset": 0.0,
                "line": spread.get(eid),
                **ctx,
            }
        )

    cache = json.loads(
        (REPO / "outputs" / "nba" / "total_v14" / "dataset_cache.json").read_text(encoding="utf-8")
    )
    feat_names = cache["feat_names"]
    extra = ["v9_1", "v9_1_hl_blend", "v10_avail", "iso180_avail", "iso90_avail", "matchup_ridge"]
    total_rows = []
    for r in [*cache["tr_rows"], *cache["va_rows"], *cache["s27_rows"]]:
        eid = str(r["event_id"])
        level = float(r["lg_tot_45"])
        total_rows.append(
            {
                "split": split_of(r["date"]),
                "date": r["date"],
                # level-free inputs: the league scoring level is added back as the offset
                "x": [float(v) for v in r["feat"]] + [float(r[k]) - level for k in extra],
                "actual": float(r["actual"]),
                "player": float(r["v10_avail"]),
                "offset": level,
                "line": total.get(eid),
                **context.get(eid, {"injury": 0.0, "season": 0.0, "b2b": 0.0}),
            }
        )

    results = {
        "margin": study("margin", margin_rows, names, None),
        "total": study("total", total_rows, [*feat_names, *extra], "lg_tot_45"),
    }
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
