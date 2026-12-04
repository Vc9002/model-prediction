"""Fit nfl-moneyline-line-lr-v5: the home side's win probability from the point spread alone.

    python scripts/fit_nfl_moneyline_line.py --data-root <data> [--out config/models/<id>.json]

One feature, ``home_favouritism_points`` (positive means the home side is favoured), on the repo's 60/20/20
chronological split: coefficients from the first cohort, the reference confidence threshold from the second,
and the third graded once against the serving champion on the same games. Accuracy only: log loss, Brier,
winner-correct and calibration.

The fit reads **closing** lines (nflverse); serving reads the line stored before the decision, usually
earlier. No window here is blind: ``outputs/nfl_research/ml_accuracy_261203/REPORT.md`` had already scored
a line-only fit on these games. Never overwrites an artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_prediction import validation
from model_prediction.calibration import calibration_metrics
from model_prediction.features.base import FeatureStore
from model_prediction.features.nfl_pregame_line import HOME_FAVOURITISM_FEATURE
from model_prediction.models.learned_market import (
    LearnedMarketArtifact,
    build_artifact,
    learn_confidence_threshold,
)

MODEL_VERSION = "nfl-moneyline-line-lr-v5"
CHAMPION_PATH = ROOT / "config" / "models" / "nfl-elo-trend-lr-v4.json"
FEATURES = (HOME_FAVOURITISM_FEATURE,)


def newest_snapshot(data_root: Path) -> Path:
    folders = sorted(
        p.parent for p in (data_root / "processed/nfl/efficiency_snapshots").glob("*/manifest.json")
    )
    if not folders:
        raise SystemExit("no efficiency snapshot with a schedule: nothing to read closing lines from")
    return folders[-1]


def lined_rows(data_root: Path) -> tuple[list[validation.ValidationRow], int, str]:
    """Walk-forward NFL rows that have a closing line, built from a scratch copy of the two inputs."""
    snapshot = newest_snapshot(data_root)
    with tempfile.TemporaryDirectory() as tmp:
        nfl = Path(tmp) / "processed" / "nfl"
        target = nfl / "efficiency_snapshots" / snapshot.name
        target.mkdir(parents=True)
        shutil.copyfile(data_root / "processed/nfl/games.jsonl", nfl / "games.jsonl")
        for name in ("manifest.json", "schedule.parquet"):
            shutil.copyfile(snapshot / name, target / name)
        rows = validation.build_walk_forward_rows(FeatureStore(Path(tmp)), "nfl")
    lined = [row for row in rows if row.home_favouritism_points is not None]
    return lined, len(rows) - len(lined), snapshot.name


def accuracy(probabilities: Sequence[float], rows: Sequence[validation.ValidationRow]) -> dict[str, object]:
    pairs = [(min(1 - 1e-12, max(1e-12, p)), row.outcome) for p, row in zip(probabilities, rows, strict=True)]
    n = len(pairs)
    return {
        "games": n,
        "brier_score": round(sum((p - y) ** 2 for p, y in pairs) / n, 6),
        "log_loss": round(-sum(math.log(p if y else 1 - p) for p, y in pairs) / n, 6),
        "winner_rate": round(sum((p >= 0.5) == bool(y) for p, y in pairs) / n, 6),
        "calibration": calibration_metrics([p for p, _ in pairs], [y for _, y in pairs]),
    }


def fit(data_root: Path) -> dict[str, object]:
    rows, without_line, snapshot = lined_rows(data_root)
    train, tune, holdout, split = validation.chronological_split(rows)
    model = validation._fit(train, FEATURES)
    threshold, _ = learn_confidence_threshold(
        validation._predict(model, tune, FEATURES),
        [row.outcome for row in tune],
        target_hit_rate=validation.PRIMARY_THRESHOLD_TARGET_HIT_RATE,
        minimum_calls=validation.MINIMUM_CALLS,
    )
    probabilities = validation._predict(model, holdout, FEATURES)
    champion = LearnedMarketArtifact.load(CHAMPION_PATH)
    champion_probabilities = [
        champion.probability("moneyline", {"elo_probability": r.elo_probability, "trend_gap": r.trend_gap})
        for r in holdout
    ]
    ours, theirs = accuracy(probabilities, holdout), accuracy(champion_probabilities, holdout)
    called = [
        (p, r.outcome) for p, r in zip(probabilities, holdout, strict=True) if max(p, 1 - p) >= threshold
    ]
    hits = sum((p >= 0.5) == bool(y) for p, y in called)
    failures = [
        f"holdout {name} not better than {champion.version}"
        for name in ("log_loss", "brier_score")
        if not ours[name] < theirs[name]
    ]
    return build_artifact(
        sport="nfl",
        model_version=MODEL_VERSION,
        market_models={
            "moneyline": {
                "feature_names": list(FEATURES),
                "coefficients": [round(float(model.coef_[0][0]), 10)],
                "intercept": round(float(model.intercept_[0]), 10),
                "confidence_threshold": round(float(threshold), 8),
                "positive_class": "home",
            }
        },
        training={
            "coefficient_fit": split["train"],
            "threshold_selection": split["validation"],
            "locked_holdout": split["locked_holdout"],
            "threshold_source": "later validation cohort; never locked holdout",
            "walk_forward_features": True,
            "market_inputs_used": True,
            "line_in_fit": f"closing, nflverse schedule snapshot {snapshot}",
            "line_in_serving": "stored ESPN consensus observed at or before the decision",
            "games_without_a_line_dropped": without_line,
        },
        qualification={
            "framework": "locked_complete_date_60_20_20_accuracy",
            "market_type": "moneyline",
            "locked_holdout": True,
            "blind": False,
            "caveats": [
                "inputs are closing lines; serving reads earlier lines, so live accuracy is likely worse than this",
                (
                    "the holdout overlaps the champion's own fit and threshold windows (2024-08 to 2025-11), "
                    "so the champion is not out of sample on all of it"
                ),
                "the games include early-season weeks serving does not price (10 games per team first)",
                "calls counts nearly every game: only a pick'em falls below the reference threshold",
            ],
            "qualified": not failures,
            "failures": failures,
            "total_predictions": len(holdout),
            "calls": len(called),
            "hits": hits,
            "hit_rate": round(hits / len(called), 6) if called else None,
            **ours,
            "champion_on_the_same_games": {"model_version": champion.version, **theirs},
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "config" / "models" / f"{MODEL_VERSION}.json")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    artifact = fit(args.data_root)
    args.out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: artifact[k] for k in ("market_models", "training", "qualification")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
