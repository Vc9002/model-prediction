"""NBA-5 (exploratory): injury availability in the moneyline, finished on the games after 2026-02-22.

    PYTHONPATH=src python scripts/nba_research/playoffs_261204/availability.py --work <scratch dir>

Pin: ``outputs/nba/playoffs_261204/PIN.md``. Candidate ``E1_AVAIL`` of the 2026-11-29 moneyline study,
unchanged. Completed seasons only; inputs are read, never written.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import setup_paths as paths  # first: puts this checkout's src on the import path

# isort: split
import numpy as np
import po_core as core
from sklearn.linear_model import LogisticRegression

TRAIN_END = "2025-06-22"
VALIDATION_END = "2026-02-22"
FEATURE_END = VALIDATION_END
PARITY_FROM = "2026-02-01"
AVAIL_FIELDS = ("avail_ok", "miss_min_h", "miss_min_a", "miss_pts_h", "miss_pts_a", "q_min_h", "q_min_a")
REPORT_MONTHS = ("2026-01", "2026-02", "2026-03", "2026-04")
PUBLISHED = {"E1_AVAIL": 0.2196, "C0_ELO": 0.2223, "v5": 0.2232}


def extended_index(work: Path) -> tuple[Path, dict[str, Any]]:
    """The stored index to 02-22 plus later dates rebuilt from the parsed report rows."""
    stored = core.read_jsonl(paths.LIVE / "research/nba_v10/player/injury_index.jsonl")
    rows: list[dict[str, Any]] = []
    for month in REPORT_MONTHS:
        rows.extend(
            core.read_jsonl(
                paths.LIVE / f"research/nba_v10/injury_reports/rows/{month}.jsonl.gz",
                lambda r: PARITY_FROM <= r["game_date"] < core.CUTOFF,
            )
        )
    rebuilt = json.loads(json.dumps(core.injury_index(rows)))
    old = {r["game_date"]: r for r in stored}
    overlap = [r for r in rebuilt if r["game_date"] <= FEATURE_END]
    differing = [r["game_date"] for r in overlap if r != old.get(r["game_date"])]
    expected = [d for d in old if PARITY_FROM <= d <= FEATURE_END]
    if differing or len(overlap) != len(expected):
        raise SystemExit(f"injury index gate failed: {len(differing)} differing dates {differing[:5]}")
    later = [r for r in rebuilt if r["game_date"] > FEATURE_END]
    work.mkdir(parents=True, exist_ok=True)
    target = work / "injury_index_to_0701.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for entry in [*stored, *later]:
            handle.write(json.dumps(entry) + "\n")
    gate = {
        "overlap_dates_equal": len(overlap),
        "dates_added": len(later),
        "last_date": later[-1]["game_date"],
    }
    return target, gate


def walk_features(index: Path) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """The shooting-swings walk with its end moved to the cut-off; same inputs, same code."""
    swings = paths.load_module("nba_po_swings", "scripts/research/nba_shooting_swings/features.py")
    root = paths.RUNTIME / "nba_shooting_swings"
    games = core.read_jsonl(
        root / "games.jsonl",
        lambda g: (
            g["date"] < core.CUTOFF and g["home_id"] in swings.TEAM_LOC and g["away_id"] in swings.TEAM_LOC
        ),
    )
    wanted = {g["event_id"] for g in games}
    teams: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in core.read_jsonl(root / "team_games.jsonl", lambda r: r["event_id"] in wanted):
        teams[r["event_id"]][r["side"]] = r
    players: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(root / "player_games.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["event_id"] in wanted:
                players[r["event_id"]].append(r)
    params = json.loads((root / "tune.json").read_text(encoding="utf-8"))
    swings.INJ_INDEX = index
    swings.LOCK_DATE = core.CUTOFF
    walked = swings.walk(games, teams, players, params, end_date=core.CUTOFF)
    new = {str(r["event_id"]): r for r in walked}
    stored = core.read_jsonl(root / "features.jsonl", lambda r: r["date"] <= FEATURE_END)
    worst = 0.0
    for old in stored:
        fresh = new[str(old["event_id"])]
        worst = max(worst, *(abs(float(fresh["f"][k]) - float(old["f"][k])) for k in AVAIL_FIELDS))
    earlier = sum(r["date"] <= FEATURE_END for r in walked)
    if worst > 1e-9 or earlier != len(stored):
        raise SystemExit(f"feature gate failed: worst gap {worst}, rows {earlier} against {len(stored)}")
    features = {k: {n: float(r["f"][n]) for n in AVAIL_FIELDS} for k, r in new.items()}
    gate = {
        "stored_rows_equal": len(stored),
        "worst_gap": worst,
        "latest_date": max(r["date"] for r in walked),
    }
    return features, gate


class Fitted:
    """Standardised logistic regression, as the study's ``Fitted``."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.mean = x.mean(axis=0)
        self.scale = np.where(x.std(axis=0) > 0, x.std(axis=0), 1.0)
        self.model = LogisticRegression(max_iter=2_000, solver="lbfgs").fit((x - self.mean) / self.scale, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba((x - self.mean) / self.scale)[:, 1]

    def coefficients(self, names: tuple[str, ...]) -> dict[str, float]:
        raw = self.model.coef_[0] / self.scale
        return {
            **{n: float(c) for n, c in zip(names, raw, strict=True)},
            "intercept": float(self.model.intercept_[0] - raw @ self.mean),
        }


def models(rows: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    y = np.array([r["outcome"] for r in rows])
    date = np.array([r["date"] for r in rows])
    covered = np.array([r["avail_ok"] == 1.0 for r in rows])
    elo = core.logit(np.array([r["elo_probability"] for r in rows]))[:, None]
    full = np.column_stack(
        [elo[:, 0], [r["miss_min_diff"] for r in rows], [r["miss_pts_diff"] for r in rows]]
    )
    train = date <= TRAIN_END
    c0 = Fitted(elo[train], y[train])
    c0_covered = Fitted(elo[train & covered], y[train & covered])
    e1 = Fitted(full[train & covered], y[train & covered])
    p_c0 = c0.predict(elo)
    preds = {
        "v5": np.array([r["p_v5"] for r in rows]),
        "C0_ELO": p_c0,
        "C0_covered_train": c0_covered.predict(elo),
        "E1_AVAIL": np.where(covered, e1.predict(full), p_c0),
    }
    notes = {
        "train_games": int(train.sum()),
        "train_covered": int((train & covered).sum()),
        "coefficients": {
            "C0_ELO": c0.coefficients(("elo_logit",)),
            "C0_covered_train": c0_covered.coefficients(("elo_logit",)),
            "E1_AVAIL": e1.coefficients(("elo_logit", "miss_min_diff", "miss_pts_diff")),
        },
    }
    return preds, notes


def block(rows: list[dict[str, Any]], preds: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, Any]:
    y = np.array([r["outcome"] for r in rows])[mask]
    date = np.array([r["date"] for r in rows])[mask]
    out: dict[str, Any] = {"n": int(mask.sum()), "dates": len(set(date)), "models": {}, "pairs": {}}
    for name, p in preds.items():
        columns = core.game_columns(p[mask], y)
        out["models"][name] = {k: float(v.mean()) for k, v in columns.items()}
        out["models"][name]["slope"], out["models"][name]["intercept"] = core.calibration_slope(p[mask], y)
    for reference in ("C0_ELO", "v5", "C0_covered_train"):
        out["pairs"][f"E1_minus_{reference}"] = core.paired(
            preds["E1_AVAIL"][mask], preds[reference][mask], y, date
        )
    out["pairs"]["C0_ELO_minus_v5"] = core.paired(preds["C0_ELO"][mask], preds["v5"][mask], y, date)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    index, index_gate = extended_index(args.work)
    features, feature_gate = walk_features(index)
    rows = core.read_jsonl(
        paths.RUNTIME / "nba_moneyline_accuracy/rows_serving.jsonl", lambda r: r["date"] < core.CUTOFF
    )
    for row in rows:
        f = features.get(str(row["event_id"]))
        ok = f is not None and f["avail_ok"] == 1.0
        row["avail_ok"] = float(ok)
        row["miss_min_diff"] = f["miss_min_h"] - f["miss_min_a"] if ok else 0.0
        row["miss_pts_diff"] = f["miss_pts_h"] - f["miss_pts_a"] if ok else 0.0
    preds, notes = models(rows)
    date = np.array([r["date"] for r in rows])
    covered = np.array([r["avail_ok"] == 1.0 for r in rows])
    regular = np.array([r["season_type"] == "regular-season" for r in rows])
    validation = (date > TRAIN_END) & (date <= VALIDATION_END)
    held = date > VALIDATION_END
    y = np.array([r["outcome"] for r in rows])
    reproduced = {name: float(np.mean((preds[name][validation] - y[validation]) ** 2)) for name in PUBLISHED}
    if any(round(reproduced[n], 4) != v for n, v in PUBLISHED.items()):
        raise SystemExit(f"validation gate failed: {reproduced} against {PUBLISHED}")
    month = np.array([d[:7] for d in date])
    result = {
        "gates": {"injury_index": index_gate, "features": feature_gate, "validation_brier": reproduced},
        "fits": notes,
        "coverage": {
            "validation": [int(validation.sum()), int((validation & covered).sum())],
            "held_regular": [int((held & regular).sum()), int((held & regular & covered).sum())],
            "held_postseason": [int((held & ~regular).sum()), int((held & ~regular & covered).sum())],
        },
        "validation_all": block(rows, preds, validation),
        "validation_covered": block(rows, preds, validation & covered),
        "held_covered": block(rows, preds, held & covered),
        "held_regular_all": block(rows, preds, held & regular),
        "held_covered_by_month": {
            m: block(rows, preds, held & covered & (month == m)) for m in sorted(set(month[held & covered]))
        },
    }
    # Added after the read, not pinned: the held window favoured bolder forecasts, so each model is
    # also given its own in-window slope and intercept. In-sample for both; it only asks whether the
    # add-on's gain survives once sharpness is taken out.
    result["post_hoc_recalibrated_in_window"] = {}
    for name, mask in (("validation_covered", validation & covered), ("held_covered", held & covered)):
        refit = {}
        for model in ("C0_ELO", "E1_AVAIL"):
            slope, intercept = core.calibration_slope(preds[model][mask], y[mask])
            refit[model] = 1 / (1 + np.exp(-(slope * core.logit(preds[model][mask]) + intercept)))
        result["post_hoc_recalibrated_in_window"][name] = core.paired(
            refit["E1_AVAIL"], refit["C0_ELO"], y[mask], date[mask]
        )
    primary = result["held_covered"]["pairs"]["E1_minus_C0_ELO"]
    earlier = result["validation_covered"]["pairs"]["E1_minus_C0_ELO"]
    result["supported"] = all(
        primary[m]["ci95.00"][1] < 0 and earlier[m]["delta"] < 0 for m in ("brier", "log_loss")
    )
    (paths.OUT / "availability.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["gates"]))
    print(json.dumps(result["coverage"]))
    print(json.dumps(result["fits"]))
    for name in ("validation_covered", "held_covered", "held_regular_all"):
        entry = result[name]
        print(name, entry["n"], entry["dates"])
        for model, m in entry["models"].items():
            print("  ", model, {k: round(v, 4) for k, v in m.items()})
        for pair, p in entry["pairs"].items():
            print(
                "  ",
                pair,
                {
                    k: (round(p[k]["delta"], 5), [round(v, 5) for v in p[k]["ci95.00"]])
                    for k in ("brier", "log_loss", "winner")
                },
            )
    for m, entry in result["held_covered_by_month"].items():
        p = entry["pairs"]["E1_minus_C0_ELO"]
        print(m, entry["n"], round(p["brier"]["delta"], 5), round(p["log_loss"]["delta"], 5))
    for name, p in result["post_hoc_recalibrated_in_window"].items():
        print(
            "post hoc recalibrated",
            name,
            {k: (round(p[k]["delta"], 5), p[k]["ci95.00"]) for k in ("brier", "log_loss")},
        )
    print("supported", result["supported"])


if __name__ == "__main__":
    main()
