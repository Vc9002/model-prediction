"""NBA moneyline accuracy study: baseline for nba-elo-trend-lr-v5 and shadow challengers.

Research only. Reads the repo game store and research tables; writes result JSON under
E:/model-prediction-runtime/research/nba_moneyline_accuracy/. Nothing is registered or promoted.

Splits are v5's own recorded boundaries (train to 2025-06-22, validation to 2026-02-22, locked
holdout after), applied with validation.chronological_split. Every model is fit on train only;
settings are chosen on validation only; the holdout is read by one run of ``study.py holdout``,
which refuses to run twice.

Candidate list, fixed before any holdout read (all compared against frozen v5):

  HOME      constant: train home-win rate                        (baseline, not a candidate)
  ELO_RAW   elo_probability as produced, no regression           (baseline, not a candidate)
  V5_REFIT  v5's three features refit on train (control: should equal v5)
  A1_PLATT  v5 probability, Platt-rescaled on the validation window
  A2_LOGIT  v5's features with logit(elo_probability) in place of the raw probability
  B1_SCHED  v5's features + rest_disparity, back_to_back_gap, games_last_7_gap (repo variant
            elo_trend_defense_schedule)
  B2_TRAVEL B1 + per-side back-to-back, 4-in-6, travel miles and time-zone shift
  C0_ELO    logit(Elo) alone, default Elo settings (control for the C and D families)
  C1_TUNED  logit(Elo) with K, home advantage and offseason regression picked on validation
  C2_SPLIT  C1's Elo + per-team home/road split (shrinkage picked on validation)
  C3_WARM   logit(Elo) with ratings warmed up from 2016-17 instead of a 2024-01 cold start
  D1_MARGIN C0 + opponent-adjusted decayed point-margin rating (decay picked on validation)
  E1_AVAIL  C0 + injury-report availability; validation window only (no holdout coverage)
  COMBO     union of the parts of A2/B/C/D that lowered validation Brier against their control
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import product
from types import SimpleNamespace
from typing import Any

import features as ft
import numpy as np
from common import (
    OUT,
    REPO,
    SWINGS,
    TRAIN_END,
    VALIDATION_END,
    calibration_line,
    ece,
    favorite_reliability,
    load_jsonl,
    logit,
    metrics,
    nba_season,
    paired_block_bootstrap,
    reliability,
)
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(REPO / "src"))

from model_prediction.production_feature_ablation import _holm
from model_prediction.validation import chronological_split

LEDGER_DB = "E:/model-prediction-runtime/ledgers/ledgers.db"
FROZEN = OUT / "frozen.json"
VALIDATION_RESULTS = OUT / "validation_results.json"
HOLDOUT_RESULTS = OUT / "holdout_results.json"

V5_FEATURES = ("elo_probability", "trend_gap", "defensive_trend_gap")
SCHED_FEATURES = ("rest_disparity", "back_to_back_gap", "games_last_7_gap")
TRAVEL_FEATURES = ("b2b_h", "b2b_a", "g4in6_h", "g4in6_a", "miles_h", "miles_a", "tz_a")
ELO_GRID = list(product((12.0, 16.0, 20.0, 24.0, 28.0), (50.0, 70.0, 90.0, 110.0), (0.2, 0.35, 0.5)))
SPLIT_GRID = (20.0, 50.0)
MARGIN_GRID = (0.03, 0.05, 0.08, 0.12)
TESTED = (
    "A1_PLATT",
    "A2_LOGIT",
    "B1_SCHED",
    "B2_TRAVEL",
    "C0_ELO",
    "C1_TUNED",
    "C2_SPLIT",
    "C3_WARM",
    "D1_MARGIN",
    "COMBO",
)
BONFERRONI_ALPHA = 0.05 / len(TESTED)


# ---------------------------------------------------------------- data


def load_rows() -> list[dict[str, Any]]:
    rows = load_jsonl(OUT / "rows_serving.jsonl")
    games = ft.load_games(REPO / "data/processed/nba/games.jsonl")
    default_elo = ft.elo_walk(games)
    # Gate: the incremental Elo must equal the tooling's per-day rebuild before it is tuned.
    worst = max(abs(default_elo[r["event_id"]]["p"] - r["elo_probability"]) for r in rows)
    if worst > 1e-9:
        raise SystemExit(f"incremental Elo differs from build_walk_forward_rows by {worst}")
    schedule = ft.schedule_walk(games)
    long_games = ft.load_games(OUT / "long_store/processed/nba/games.jsonl")
    warm = ft.elo_walk(long_games)
    avail = {}
    for row in load_jsonl(SWINGS / "features.jsonl"):
        f = row.get("f") or {}
        if f.get("avail_ok") == 1.0:
            avail[str(row["event_id"])] = (
                f["miss_min_h"] - f["miss_min_a"],
                f["miss_pts_h"] - f["miss_pts_a"],
            )
    for row in rows:
        event_id = row["event_id"]
        row["logit_elo"] = logit(row["elo_probability"])
        row["logit_elo_warm"] = logit(warm[event_id]["p"])
        row.update(schedule[event_id])
        row["avail_ok"] = float(event_id in avail)
        row["miss_min_diff"], row["miss_pts_diff"] = avail.get(event_id, (0.0, 0.0))
    return rows


def split_rows(rows: Sequence[dict[str, Any]]) -> tuple[list[int], list[int], list[int], dict[str, Any]]:
    """Index lists from validation.chronological_split at v5's recorded boundaries."""
    handles = [SimpleNamespace(date=row["date"], index=i) for i, row in enumerate(rows)]
    train, validation, holdout, meta = chronological_split(
        handles, train_end_date=TRAIN_END, validation_end_date=VALIDATION_END
    )
    return [h.index for h in train], [h.index for h in validation], [h.index for h in holdout], meta


# ---------------------------------------------------------------- models


class Fitted:
    """Standardised logistic regression fit on the train rows only."""

    def __init__(
        self, rows: Sequence[dict[str, Any]], train: Sequence[int], names: Sequence[str], *, raw: bool = False
    ):
        self.names = tuple(names)
        x = self._x(rows, train)
        # raw=True mirrors validation._fit (unscaled inputs, default C) for the v5-form controls.
        self.mean = np.zeros(x.shape[1]) if raw else x.mean(axis=0)
        self.scale = np.ones(x.shape[1]) if raw else np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
        self.model = LogisticRegression(max_iter=2_000, solver="lbfgs")
        self.model.fit((x - self.mean) / self.scale, [rows[i]["outcome"] for i in train])

    def _x(self, rows: Sequence[dict[str, Any]], index: Sequence[int]) -> np.ndarray:
        return np.array([[float(rows[i][n]) for n in self.names] for i in index])

    def predict(self, rows: Sequence[dict[str, Any]]) -> np.ndarray:
        x = self._x(rows, range(len(rows)))
        return self.model.predict_proba((x - self.mean) / self.scale)[:, 1]

    def coefficients(self) -> dict[str, float]:
        out = {n: float(c / s) for n, c, s in zip(self.names, self.model.coef_[0], self.scale, strict=True)}
        out["intercept"] = float(
            self.model.intercept_[0] - sum(out[n] * m for n, m in zip(self.names, self.mean, strict=True))
        )
        return out


def platt(p: np.ndarray, y: np.ndarray, fit_index: Sequence[int]) -> tuple[np.ndarray, dict[str, float]]:
    x = np.array([[logit(v)] for v in p])
    model = LogisticRegression(C=1e6, max_iter=2_000).fit(x[list(fit_index)], y[list(fit_index)])
    return model.predict_proba(x)[:, 1], {
        "slope": float(model.coef_[0][0]),
        "intercept": float(model.intercept_[0]),
    }


def brier_on(p: np.ndarray, y: np.ndarray, index: Sequence[int]) -> float:
    idx = list(index)
    return float(((p[idx] - y[idx]) ** 2).mean())


def build_candidates(
    rows: list[dict[str, Any]],
    train: list[int],
    validation: list[int],
    frozen: dict[str, Any] | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit every candidate on train. With ``frozen`` None, settings are chosen on validation Brier;
    otherwise the frozen settings are replayed and nothing is selected."""
    y = np.array([r["outcome"] for r in rows])
    games = ft.load_games(REPO / "data/processed/nba/games.jsonl")
    chosen: dict[str, Any] = dict(frozen or {})
    preds: dict[str, np.ndarray] = {}
    notes: dict[str, Any] = {}

    def fit(name: str, names: Sequence[str], *, raw: bool = False) -> np.ndarray:
        model = Fitted(rows, train, names, raw=raw)
        notes[name] = {"features": list(names), "coefficients": model.coefficients()}
        return model.predict(rows)

    def pick(key: str, options: Sequence[Any], score: Callable[[Any], float]) -> Any:
        if frozen is not None:
            value = frozen[key]
            return tuple(value) if isinstance(value, list) else value
        scored = [(score(option), i) for i, option in enumerate(options)]
        best = options[min(scored)[1]]
        chosen[key] = best
        chosen[f"{key}_validation_brier"] = {
            str(o): round(s, 6) for (s, _), o in zip(scored, options, strict=True)
        }
        return best

    home_rate = float(y[train].mean())
    preds["HOME"] = np.full(len(rows), home_rate)
    preds["ELO_RAW"] = np.array([r["elo_probability"] for r in rows])
    preds["V5"] = np.array([r["p_v5"] for r in rows])
    preds["V5_REFIT"] = fit("V5_REFIT", V5_FEATURES, raw=True)

    # (a) calibration. The final Platt map is fit on the whole validation window; the validation
    # check uses a map fit on the first half of validation dates and scored on the second half.
    preds["A1_PLATT"], notes["A1_PLATT"] = platt(preds["V5"], y, validation)
    preds["A2_LOGIT"] = fit("A2_LOGIT", ("logit_elo", "trend_gap", "defensive_trend_gap"))

    # (b) schedule
    preds["B1_SCHED"] = fit("B1_SCHED", V5_FEATURES + SCHED_FEATURES, raw=True)
    preds["B2_TRAVEL"] = fit("B2_TRAVEL", V5_FEATURES + SCHED_FEATURES + TRAVEL_FEATURES)

    # (c) Elo variants
    preds["C0_ELO"] = fit("C0_ELO", ("logit_elo",))

    def with_elo(params: tuple[float, float, float], shrink: float | None = None) -> None:
        walk = ft.elo_walk(
            games, k=params[0], home_advantage=params[1], offseason_regression=params[2], split_shrink=shrink
        )
        for row in rows:
            record = walk[row["event_id"]]
            row["logit_elo_tuned"] = logit(record["p"])
            row["split_home_team"] = record.get("split_home_team", 0.0)
            row["split_away_team"] = record.get("split_away_team", 0.0)

    def elo_score(params: tuple[float, float, float]) -> float:
        with_elo(params)
        return brier_on(Fitted(rows, train, ("logit_elo_tuned",)).predict(rows), y, validation)

    elo_params = pick("elo_params", ELO_GRID, elo_score)
    with_elo(elo_params)
    preds["C1_TUNED"] = fit("C1_TUNED", ("logit_elo_tuned",))

    split_names = ("logit_elo_tuned", "split_home_team", "split_away_team")

    def split_score(shrink: float) -> float:
        with_elo(elo_params, shrink)
        return brier_on(Fitted(rows, train, split_names).predict(rows), y, validation)

    split_shrink = pick("split_shrink", SPLIT_GRID, split_score)
    with_elo(elo_params, split_shrink)
    preds["C2_SPLIT"] = fit("C2_SPLIT", split_names)
    preds["C3_WARM"] = fit("C3_WARM", ("logit_elo_warm",))

    # (d) opponent-adjusted margin rating
    def with_margin(alpha: float) -> None:
        walk = ft.margin_rating_walk(games, alpha=alpha)
        for row in rows:
            row["margin_rating_gap"] = walk[row["event_id"]]

    def margin_score(alpha: float) -> float:
        with_margin(alpha)
        return brier_on(Fitted(rows, train, ("logit_elo", "margin_rating_gap")).predict(rows), y, validation)

    with_margin(pick("margin_alpha", MARGIN_GRID, margin_score))
    preds["D1_MARGIN"] = fit("D1_MARGIN", ("logit_elo", "margin_rating_gap"))

    # (e) availability: fit on covered train rows; uncovered rows fall back to the C0 control.
    covered_train = [i for i in train if rows[i]["avail_ok"] == 1.0]
    avail_model = Fitted(rows, covered_train, ("logit_elo", "miss_min_diff", "miss_pts_diff"))
    notes["E1_AVAIL"] = {"coefficients": avail_model.coefficients(), "covered_train": len(covered_train)}
    covered = np.array([r["avail_ok"] == 1.0 for r in rows])
    preds["E1_AVAIL"] = np.where(covered, avail_model.predict(rows), preds["C0_ELO"])

    # COMBO: parts that lowered validation Brier against their own control.
    if frozen is None:
        vb = {name: brier_on(p, y, validation) for name, p in preds.items()}
        parts: list[str] = []
        elo_name = "logit_elo"
        if vb["C3_WARM"] < min(vb["C0_ELO"], vb["C1_TUNED"]):
            elo_name = "logit_elo_warm"
        elif vb["C1_TUNED"] < vb["C0_ELO"]:
            elo_name = "logit_elo_tuned"
        parts.append(elo_name)
        if vb["A2_LOGIT"] < vb["C0_ELO"]:
            parts += ["trend_gap", "defensive_trend_gap"]
        if vb["B2_TRAVEL"] < min(vb["B1_SCHED"], vb["V5_REFIT"]):
            parts += [*SCHED_FEATURES, *TRAVEL_FEATURES]
        elif vb["B1_SCHED"] < vb["V5_REFIT"]:
            parts += list(SCHED_FEATURES)
        if vb["C2_SPLIT"] < vb["C1_TUNED"] and elo_name == "logit_elo_tuned":
            parts += ["split_home_team", "split_away_team"]
        if vb["D1_MARGIN"] < vb["C0_ELO"]:
            parts.append("margin_rating_gap")
        chosen["combo_features"] = parts
    preds["COMBO"] = fit("COMBO", tuple(chosen["combo_features"]))
    return preds, {"chosen": chosen, "notes": notes, "home_rate": home_rate}


# ---------------------------------------------------------------- reporting


def describe(p: np.ndarray, y: np.ndarray, index: Sequence[int]) -> dict[str, Any]:
    idx = list(index)
    out: dict[str, Any] = metrics(p[idx], y[idx])
    if len(idx) >= 50 and float(np.std(p[idx])) > 0:
        out["calibration"] = calibration_line(p[idx], y[idx])
        out["ece"] = ece(p[idx], y[idx])
    return out


def breakdown(
    rows: Sequence[dict[str, Any]], p: np.ndarray, y: np.ndarray, index: Sequence[int]
) -> dict[str, Any]:
    idx = list(index)
    groups: dict[str, dict[str, list[int]]] = {
        k: defaultdict(list) for k in ("season", "month", "favorite", "season_type")
    }
    for i in idx:
        groups["season"][nba_season(rows[i]["date"])].append(i)
        groups["month"][rows[i]["date"][:7]].append(i)
        groups["favorite"]["home favoured (p >= 50%)" if p[i] >= 0.5 else "away favoured (p < 50%)"].append(i)
        groups["season_type"][str(rows[i]["season_type"])].append(i)
    out: dict[str, Any] = {
        "overall": describe(p, y, idx),
        "reliability": reliability(p[idx], y[idx]),
        "favorite_reliability": favorite_reliability(p[idx], y[idx]),
    }
    for key, members in groups.items():
        out[key] = {name: describe(p, y, ids) for name, ids in sorted(members.items())}
    for name, ids in groups["favorite"].items():
        out.setdefault("favorite_side_reliability", {})[name] = favorite_reliability(p[ids], y[ids])
    return out


def compare(
    rows: Sequence[dict[str, Any]], preds: dict[str, np.ndarray], y: np.ndarray, index: Sequence[int]
) -> dict[str, Any]:
    idx = list(index)
    dates = [rows[i]["date"] for i in idx]
    out = {}
    for name, p in preds.items():
        entry: dict[str, Any] = describe(p, y, idx)
        if name != "V5":
            entry["vs_v5"] = paired_block_bootstrap(
                dates, y[idx], p[idx], preds["V5"][idx], alphas=(0.05, BONFERRONI_ALPHA)
            )
        out[name] = entry
    return out


def ledger_check(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compare logged v5 pick probabilities with the replayed raw LR, and grade the logged picks."""
    by_event = {r["event_id"]: r for r in rows}
    connection = sqlite3.connect(f"file:{LEDGER_DB}?mode=ro", uri=True)
    records = connection.execute(
        "select event_id, selection, model_probability, market_probability from ledger_records "
        "where upper(sport)='NBA' and market_type like '%money%' and model_id='nba-elo-trend-lr-v5' "
        "and ledger_tier='flat' and status='settled'"
    ).fetchall()
    connection.close()
    gaps, bands = [], defaultdict(lambda: [0, 0, 0.0])
    all_game_bands: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0])
    first_date = None
    for event_id, selection, model_p, _market_p in records:
        row = by_event.get(str(event_id))
        if row is None or model_p is None:
            continue
        first_date = row["date"] if first_date is None else min(first_date, row["date"])
        replay = row["p_v5"] if str(selection).lower() == "home" else 1 - row["p_v5"]
        gaps.append(abs(replay - float(model_p)))
        won = int((row["outcome"] == 1) == (str(selection).lower() == "home"))
        band = f"{int(float(model_p) * 10) * 10}%"
        bands[band][0] += 1
        bands[band][1] += won
        bands[band][2] += float(model_p)
    for row in rows:
        if first_date is not None and row["date"] >= first_date:
            side = max(row["p_v5"], 1 - row["p_v5"])
            won = int((row["p_v5"] >= 0.5) == (row["outcome"] == 1))
            band = f"{int(side * 10) * 10}%"
            all_game_bands[band][0] += 1
            all_game_bands[band][1] += won
            all_game_bands[band][2] += side

    def table(source: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        return {
            k: {"n": v[0], "hit_rate": v[1] / v[0], "mean_model_p": v[2] / v[0]}
            for k, v in sorted(source.items())
        }

    return {
        "settled_flat_rows": len(records),
        "joined": len(gaps),
        "max_abs_gap_logged_vs_replay": max(gaps) if gaps else None,
        "median_abs_gap": float(np.median(gaps)) if gaps else None,
        "share_within_0.02": float(np.mean([g <= 0.02 for g in gaps])) if gaps else None,
        "picks_by_logged_model_probability": table(bands),
        "all_games_same_period_by_replayed_favourite_probability": table(all_game_bands),
        "period_start": first_date,
    }


def run_validate() -> None:
    rows = load_rows()
    y = np.array([r["outcome"] for r in rows])
    train, validation, _holdout, meta = split_rows(rows)
    preds, info = build_candidates(rows, train, validation, None)
    half_dates = sorted({rows[i]["date"] for i in validation})
    cut = half_dates[len(half_dates) // 2]
    first_half = [i for i in validation if rows[i]["date"] < cut]
    second_half = [i for i in validation if rows[i]["date"] >= cut]
    platt_half, platt_half_fit = platt(preds["V5"], y, first_half)
    v5 = preds["V5"]
    results = {
        "split": meta,
        "chosen": info["chosen"],
        "notes": info["notes"],
        "baseline_v5": {
            "train": breakdown(rows, v5, y, train),
            "validation": breakdown(rows, v5, y, validation),
        },
        "baseline_elo_raw": {
            "train": breakdown(rows, preds["ELO_RAW"], y, train),
            "validation": breakdown(rows, preds["ELO_RAW"], y, validation),
        },
        "validation": compare(rows, preds, y, validation),
        "train": {name: describe(p, y, train) for name, p in preds.items()},
        "a1_platt_split_half_check": {
            "fit_on": f"validation dates before {cut}",
            "fit": platt_half_fit,
            "second_half": compare(rows, {"V5": v5, "A1_PLATT_first_half_fit": platt_half}, y, second_half),
        },
        "e1_avail_coverage": {
            "train": float(np.mean([rows[i]["avail_ok"] for i in train])),
            "validation": float(np.mean([rows[i]["avail_ok"] for i in validation])),
        },
    }
    # Power: the paired SE scales with 1/sqrt(dates); 2.8 x SE is the difference detectable at
    # two-sided 5% with 80% power. Holdout date count is outcome-free.
    holdout_dates = len({r["date"] for r in rows if r["date"] > VALIDATION_END})
    validation_dates = len({rows[i]["date"] for i in validation})
    results["power"] = {
        name: {
            "validation_se_brier": entry["vs_v5"]["brier"]["se"],
            "holdout_mde_brier_estimate": 2.8
            * entry["vs_v5"]["brier"]["se"]
            * (validation_dates / holdout_dates) ** 0.5,
        }
        for name, entry in results["validation"].items()
        if name in TESTED
    }
    VALIDATION_RESULTS.write_text(json.dumps(results, indent=1), encoding="utf-8")
    FROZEN.write_text(json.dumps(info["chosen"], indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info["chosen"].items() if not k.endswith("_validation_brier")}))
    for name, entry in results["validation"].items():
        delta = entry.get("vs_v5", {}).get("brier", {})
        print(
            f"{name:10s} n={entry['n']} acc={entry['winner_correct']:.4f} brier={entry['brier']:.5f} ll={entry['log_loss']:.5f} d_brier={delta.get('delta', 0):+.5f} ci={delta.get('ci95')}"
        )


def run_holdout() -> None:
    if HOLDOUT_RESULTS.exists():
        raise SystemExit("holdout already read once; refusing a second run")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    rows = load_rows()
    y = np.array([r["outcome"] for r in rows])
    train, validation, holdout, meta = split_rows(rows)
    preds, info = build_candidates(rows, train, validation, frozen)
    table = compare(rows, preds, y, holdout)
    # Two-sided bootstrap p-values (normal approximation on the paired SE), Holm-adjusted.
    from scipy.stats import norm

    for metric in ("brier", "log_loss"):
        raw = {
            n: float(
                2
                * norm.sf(
                    abs(table[n]["vs_v5"][metric]["delta"]) / max(table[n]["vs_v5"][metric]["se"], 1e-12)
                )
            )
            for n in TESTED
        }
        for name, value in _holm(raw).items():
            table[name]["vs_v5"][metric]["p_raw"] = raw[name]
            table[name]["vs_v5"][metric]["p_holm"] = value
    covered = [i for i in holdout if rows[i]["avail_ok"] == 1.0]
    non_regular = [i for i in holdout if rows[i]["season_type"] != "regular-season"]
    everything = list(range(len(rows)))
    results = {
        "split": meta,
        "frozen": frozen,
        "notes": info["notes"],
        "holdout": table,
        "holdout_regular_season_only": compare(
            rows, preds, y, [i for i in holdout if rows[i]["season_type"] == "regular-season"]
        ),
        "holdout_counts": {
            "all": len(holdout),
            "non_regular_season": len(non_regular),
            "availability_covered": len(covered),
        },
        "baseline_v5": {
            "holdout": breakdown(rows, preds["V5"], y, holdout),
            "all_rows": breakdown(rows, preds["V5"], y, everything),
            "out_of_sample_rows": breakdown(rows, preds["V5"], y, validation + holdout),
        },
        "baseline_elo_raw": {
            "holdout": breakdown(rows, preds["ELO_RAW"], y, holdout),
            "all_rows": breakdown(rows, preds["ELO_RAW"], y, everything),
        },
        "baseline_home": {
            "holdout": describe(preds["HOME"], y, holdout),
            "all_rows": describe(preds["HOME"], y, everything),
            "home_rate_train": info["home_rate"],
        },
        "ledger_check": ledger_check(rows),
    }
    HOLDOUT_RESULTS.write_text(json.dumps(results, indent=1), encoding="utf-8")
    for name, entry in table.items():
        delta = entry.get("vs_v5", {})
        print(
            f"{name:10s} n={entry['n']} acc={entry['winner_correct']:.4f} brier={entry['brier']:.5f} ll={entry['log_loss']:.5f} d_brier={delta.get('brier', {}).get('delta', 0):+.5f} ci={delta.get('brier', {}).get('ci95')} d_ll={delta.get('log_loss', {}).get('delta', 0):+.5f} ci={delta.get('log_loss', {}).get('ci95')}"
        )


def run_long() -> None:
    """Descriptive only: the v5 formula over 2018-19 onward with Elo warmed up from 2016-17.

    Baselines only, no candidate is scored here. Rows before 2018-10 just warm the ratings up.
    """
    long_rows = [r for r in load_jsonl(OUT / "rows_long.jsonl") if r["date"] >= "2018-10-01"]
    y = np.array([r["outcome"] for r in long_rows])
    index = range(len(long_rows))
    results = {
        "v5_formula": breakdown(long_rows, np.array([r["p_v5"] for r in long_rows]), y, index),
        "elo_raw": breakdown(long_rows, np.array([r["elo_probability"] for r in long_rows]), y, index),
        "home": describe(np.full(len(long_rows), float(y.mean())), y, index),
    }
    (OUT / "long_sample.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(results["v5_formula"]["overall"], results["elo_raw"]["overall"], results["home"])


def run_baseline() -> None:
    """v5 only: 10-bucket reliability per season and per window. Scores no candidate."""
    rows = load_jsonl(OUT / "rows_serving.jsonl")
    p = np.array([r["p_v5"] for r in rows])
    y = np.array([r["outcome"] for r in rows])
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[f"season {nba_season(row['date'])}"].append(i)
        groups[
            f"window {'train' if row['date'] <= TRAIN_END else 'validation' if row['date'] <= VALIDATION_END else 'holdout'}"
        ].append(i)
    results = {
        name: {
            "overall": describe(p, y, ids),
            "reliability": reliability(p[ids], y[ids]),
            "favorite_reliability": favorite_reliability(p[ids], y[ids]),
        }
        for name, ids in sorted(groups.items())
    }
    (OUT / "baseline_reliability_by_season.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    for name, entry in results.items():
        print(name, entry["overall"]["n"])
        for bucket in entry["favorite_reliability"]:
            if bucket["n"]:
                print(
                    f"   {bucket['lower']:.1f} n={bucket['n']} pred={bucket['mean_p']:.3f} won={bucket['hit_rate']:.3f}"
                )


if __name__ == "__main__":
    {"validate": run_validate, "holdout": run_holdout, "long": run_long, "baseline": run_baseline}[
        sys.argv[1]
    ]()
