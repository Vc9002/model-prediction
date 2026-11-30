"""Two NBA moneyline shadow challengers: validation-only tuning, one guarded holdout read, artifacts.

Research only. Spec: ``challengers_spec_261129.json`` (sha256-pinned before any fit). Every subcommand
first checks that pin and exits non-zero on a mismatch.

  A  nba-elo-logit-v11    logistic regression on logit(Elo); K, home advantage and offseason
                          regression re-chosen on validation over a widened 324-point grid
  B  nba-elo-topband-v5.1 v5's own probability with a top-band log-odds stretch; threshold t
                          chosen on validation, stretch s fit on train band rows only

Subcommands:  validate   fit on train, choose on validation, write the frozen settings
              holdout    one guarded read of the locked holdout (refuses a second run)
              artifacts  build and gate the two JSON artifacts (``--check`` or ``--write``)

Accuracy only: winner-correct, Brier, log loss, calibration. No market price enters any metric or fit.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def _sibling(name: str) -> ModuleType:
    """Load a sibling script under a unique module name.

    Other research suites put their own ``common`` and ``features`` on sys.path, so a bare import
    could pick up the wrong directory when suites run together.
    """
    key = f"nba_moneyline_accuracy_{name}"
    cached = sys.modules.get(key)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(key, HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _bare_names(**modules: ModuleType):
    """study.py imports ``common`` and ``features`` by bare name; point them at our own copies."""
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


common = _sibling("common")
ft = _sibling("features")
with _bare_names(common=common, features=ft):
    study = _sibling("study")

sys.path.insert(0, str(common.REPO / "src"))

from model_prediction.models.learned_market import artifact_hash, top_band_logit_stretch
from model_prediction.production_feature_ablation import _holm

OUT: Path = common.OUT
SPEC = HERE / "challengers_spec_261129.json"
SPEC_SHA = HERE / "challengers_spec_261129.sha256"
V5_ARTIFACT = common.ARTIFACT
GAMES = common.REPO / "data/processed/nba/games.jsonl"

TRAIN_END = common.TRAIN_END
VALIDATION_END = common.VALIDATION_END

# Widened Elo grid, a strict superset of study.ELO_GRID (324 points). K 4 and 28, home advantage 30
# and 130, offseason regression 0.2 are the edges; regression 1.0 is a full reset and the natural
# maximum, so it is not flagged as an edge.
K_VALUES = (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 28.0)
HOME_ADVANTAGE_VALUES = (30.0, 50.0, 70.0, 90.0, 110.0, 130.0)
REGRESSION_VALUES = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
WIDE_GRID: list[tuple[float, float, float]] = list(
    product(K_VALUES, HOME_ADVANTAGE_VALUES, REGRESSION_VALUES)
)
EDGE_K = (K_VALUES[0], K_VALUES[-1])
EDGE_HOME_ADVANTAGE = (HOME_ADVANTAGE_VALUES[0], HOME_ADVANTAGE_VALUES[-1])
EDGE_REGRESSION = (REGRESSION_VALUES[0],)
BAND_THRESHOLDS = (0.70, 0.72, 0.74, 0.76, 0.78, 0.80)
MINIMUM_BAND_ROWS = 50
STRETCH_BOUNDS = (0.25, 4.0)
CONFIDENCE_THRESHOLD_FALLBACK = (
    "v5 artifact threshold (its training block carries no target_hit_rate or minimum_calls)"
)

STUDY_C0 = (20.0, 70.0, 0.35)  # study's C0_ELO: the serving defaults
LATE_SPLIT = "second read of this holdout for the C family, non-blind"


def frozen_path() -> Path:
    return OUT / "challengers_frozen.json"


def validation_path() -> Path:
    return OUT / "challengers_validation.json"


def validation_preds_path() -> Path:
    return OUT / "challengers_validation_preds.jsonl"


def holdout_path() -> Path:
    return OUT / "challengers_holdout.json"


def holdout_rows_path() -> Path:
    return OUT / "challengers_holdout_rows.jsonl"


# ---------------------------------------------------------------- the pin


def spec_digest(path: Path = SPEC) -> str:
    """sha256 of the spec with line endings normalised, so a CRLF checkout hashes the same."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_spec(spec_path: Path = SPEC, sha_path: Path = SPEC_SHA) -> str:
    """Exit non-zero unless the spec still matches the sha256 written when it was pinned."""
    if not spec_path.is_file() or not sha_path.is_file():
        raise SystemExit(f"challenger spec or its sha256 file is missing: {spec_path}")
    recorded = sha_path.read_text(encoding="utf-8").split()[0].strip().lower()
    actual = spec_digest(spec_path)
    if recorded != actual:
        raise SystemExit(f"challenger spec sha256 mismatch: pinned {recorded}, file {actual}")
    return actual


# ---------------------------------------------------------------- data


def load_games() -> list[dict[str, Any]]:
    return ft.load_games(GAMES)


def load_rows(games: Sequence[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Serving rows (3,712 NBA games) with the incremental-Elo gate that study.load_rows applies."""
    rows = common.load_jsonl(OUT / "rows_serving.jsonl")
    games = load_games() if games is None else games
    default = ft.elo_walk(games)
    worst = max(abs(default[r["event_id"]]["p"] - r["elo_probability"]) for r in rows)
    if worst > 1e-9:
        raise SystemExit(f"incremental Elo differs from build_walk_forward_rows by {worst}")
    for row in rows:
        row["logit_elo"] = common.logit(row["elo_probability"])
    return rows


def split(rows: Sequence[dict[str, Any]]) -> tuple[list[int], list[int], list[int], dict[str, Any]]:
    return study.split_rows(rows)


def mask_late_outcomes(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copies of the rows with every outcome after the validation window removed.

    ``validate`` works on the masked copy, so it cannot read a locked-holdout outcome: touching one
    raises instead of silently fitting.
    """
    return [dict(row, outcome=None) if row["date"] > VALIDATION_END else dict(row) for row in rows]


def outcome_array(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.array([np.nan if row["outcome"] is None else float(row["outcome"]) for row in rows])


# ---------------------------------------------------------------- challenger A


def a_predictions(
    games: Sequence[dict[str, Any]],
    rows: list[dict[str, Any]],
    train: Sequence[int],
    params: tuple[float, float, float],
) -> tuple[np.ndarray, dict[str, float]]:
    """A's probabilities for every row: logit(Elo at ``params``) through a regression fit on train."""
    walk = ft.elo_walk(
        games, k=params[0], home_advantage=params[1], offseason_regression=params[2], gap_days=90
    )
    for row in rows:
        row["logit_elo_tuned"] = common.logit(walk[row["event_id"]]["p"])
    model = study.Fitted(rows, train, ("logit_elo_tuned",))
    return model.predict(rows), model.coefficients()


def score_point(
    games: Sequence[dict[str, Any]],
    rows: list[dict[str, Any]],
    y: np.ndarray,
    train: Sequence[int],
    validation: Sequence[int],
    params: tuple[float, float, float],
) -> float:
    p, _ = a_predictions(games, rows, train, params)
    return study.brier_on(p, y, validation)


def is_edge(params: tuple[float, float, float]) -> dict[str, bool]:
    k, home_advantage, regression = params
    return {
        "k": k in EDGE_K,
        "home_advantage": home_advantage in EDGE_HOME_ADVANTAGE,
        "offseason_regression": regression in EDGE_REGRESSION,
    }


def axis_neighbours(params: tuple[float, float, float]) -> list[tuple[float, float, float]]:
    axes = (K_VALUES, HOME_ADVANTAGE_VALUES, REGRESSION_VALUES)
    out: list[tuple[float, float, float]] = []
    for axis, values in enumerate(axes):
        index = values.index(params[axis])
        for step in (-1, 1):
            if 0 <= index + step < len(values):
                point = list(params)
                point[axis] = values[index + step]
                out.append((point[0], point[1], point[2]))
    return out


def tune_a(
    games: Sequence[dict[str, Any]],
    rows: list[dict[str, Any]],
    train: Sequence[int],
    validation: Sequence[int],
    grid: Sequence[tuple[float, float, float]] = WIDE_GRID,
) -> dict[str, Any]:
    """Score every grid point on validation Brier and pick the optimum (ties: lower K, HA, regression)."""
    y = outcome_array(rows)
    scores = {point: score_point(games, rows, y, train, validation, point) for point in grid}
    best = min(scores, key=lambda point: (scores[point], point[0], point[1], point[2]))
    neighbours = {point: scores[point] for point in axis_neighbours(best) if point in scores}
    interior = {point: s for point, s in neighbours.items() if not any(is_edge(point).values())}
    nearest = min(interior, key=lambda point: (interior[point], point)) if interior else None
    edge = is_edge(best)
    return {
        "scores": scores,
        "best": best,
        "best_validation_brier": scores[best],
        "on_edge": any(edge.values()),
        "edge_axes": [name for name, flag in edge.items() if flag],
        "nearest_interior_neighbour": nearest,
        "gap_to_nearest_interior_neighbour": (scores[nearest] - scores[best]) if nearest else None,
    }


# ---------------------------------------------------------------- challenger B


def _logit_vec(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, common.EPS, 1 - common.EPS)
    return np.log(q / (1 - q))


def _stretch_favourite(q: np.ndarray, threshold: float, stretch: float) -> np.ndarray:
    """Vectorised twin of top_band_logit_stretch on favoured-side probabilities (fitting only)."""
    z = _logit_vec(q)
    pivot = np.log(threshold / (1 - threshold))
    stretched = np.where(q >= threshold, pivot + stretch * (z - pivot), z)
    return 1.0 / (1.0 + np.exp(-stretched))


def fit_stretch(p_v5: np.ndarray, y: np.ndarray, train: Sequence[int], threshold: float) -> dict[str, Any]:
    """Fit the stretch ``s`` on train band rows only, by log loss, bounded to [0.25, 4.0].

    ``y`` is read at train indices only; a scrambled validation or holdout outcome cannot move ``s``.
    """
    from scipy.optimize import minimize_scalar

    idx = np.array(list(train))
    p = p_v5[idx]
    q = np.maximum(p, 1 - p)
    won = ((p >= 0.5) == (y[idx] == 1)).astype(float)
    band = q >= threshold
    count = int(band.sum())
    if count < MINIMUM_BAND_ROWS:
        return {"threshold": threshold, "train_band_n": count, "skipped": True, "stretch": None}
    qb, wb = q[band], won[band]

    def loss(stretch: float) -> float:
        qs = np.clip(_stretch_favourite(qb, threshold, stretch), common.EPS, 1 - common.EPS)
        return float(-(wb * np.log(qs) + (1 - wb) * np.log(1 - qs)).mean())

    result = minimize_scalar(loss, bounds=STRETCH_BOUNDS, method="bounded", options={"xatol": 1e-10})
    return {
        "threshold": threshold,
        "train_band_n": count,
        "skipped": False,
        "stretch": float(result.x),
        "train_band_log_loss": float(result.fun),
    }


def stretch_all(p_v5: Sequence[float], threshold: float, stretch: float) -> np.ndarray:
    return np.array([top_band_logit_stretch(float(p), threshold, stretch) for p in p_v5])


def tune_b(
    rows: Sequence[dict[str, Any]],
    train: Sequence[int],
    validation: Sequence[int],
    thresholds: Sequence[float] = BAND_THRESHOLDS,
) -> dict[str, Any]:
    """Fit s per threshold on train, choose t by validation Brier over all validation games (ties: higher t)."""
    p_v5 = np.array([r["p_v5"] for r in rows])
    y = outcome_array(rows)
    v5_validation_brier = study.brier_on(p_v5, y, validation)
    table = []
    for t in thresholds:
        entry = fit_stretch(p_v5, y, train, t)
        if not entry["skipped"]:
            p = stretch_all(p_v5, t, entry["stretch"])
            entry["validation_brier"] = study.brier_on(p, y, validation)
            entry["validation_gain_vs_v5"] = v5_validation_brier - entry["validation_brier"]
        table.append(entry)
    fitted = [e for e in table if not e["skipped"]]
    if not fitted:
        raise SystemExit("no band threshold holds enough train rows")
    best = min(fitted, key=lambda e: (e["validation_brier"], -e["threshold"]))
    return {
        "table": table,
        "chosen": best,
        "v5_validation_brier": v5_validation_brier,
        "no_validation_gain": best["validation_brier"] >= v5_validation_brier,
        "stretch_at_upper_bound": best["stretch"] >= STRETCH_BOUNDS[1] - 1e-6,
        "stretch_at_lower_bound": best["stretch"] <= STRETCH_BOUNDS[0] + 1e-6,
    }


# ---------------------------------------------------------------- freezing (validation only)


def freeze(
    rows: Sequence[dict[str, Any]],
    games: Sequence[dict[str, Any]],
    *,
    grid: Sequence[tuple[float, float, float]] = WIDE_GRID,
    thresholds: Sequence[float] = BAND_THRESHOLDS,
) -> dict[str, Any]:
    """Everything chosen for A and B. Works on a masked copy, so no later outcome can be read."""
    visible = mask_late_outcomes(rows)
    train, validation, _holdout, meta = split(visible)
    latest = max(visible[i]["date"] for i in [*train, *validation])
    if latest > VALIDATION_END:
        raise SystemExit(f"validate would read an outcome dated {latest}, after {VALIDATION_END}")
    tuned = tune_a(games, visible, train, validation, grid)
    best = tuned["best"]
    _, coefficients = a_predictions(games, visible, train, best)
    b = tune_b(visible, train, validation, thresholds)
    return {
        "split": meta,
        "latest_outcome_date_read": latest,
        "a": {
            "params": list(best),
            "coefficient": coefficients["logit_elo_tuned"],
            "intercept": coefficients["intercept"],
            "on_edge": tuned["on_edge"],
            "edge_axes": tuned["edge_axes"],
            "validation_brier": tuned["best_validation_brier"],
            "nearest_interior_neighbour": (
                list(tuned["nearest_interior_neighbour"]) if tuned["nearest_interior_neighbour"] else None
            ),
            "gap_to_nearest_interior_neighbour": tuned["gap_to_nearest_interior_neighbour"],
            "grid_table": [
                {"k": k, "home_advantage": h, "offseason_regression": r, "validation_brier": s}
                for (k, h, r), s in tuned["scores"].items()
            ],
        },
        "b": {
            "threshold": b["chosen"]["threshold"],
            "stretch": b["chosen"]["stretch"],
            "validation_brier": b["chosen"]["validation_brier"],
            "v5_validation_brier": b["v5_validation_brier"],
            "no_validation_gain": b["no_validation_gain"],
            "stretch_at_upper_bound": b["stretch_at_upper_bound"],
            "stretch_at_lower_bound": b["stretch_at_lower_bound"],
            "train_band_n": b["chosen"]["train_band_n"],
            "table": b["table"],
        },
    }


# ---------------------------------------------------------------- reporting helpers


def _bootstrap(
    rows: Sequence[dict[str, Any]],
    index: Sequence[int],
    candidate: np.ndarray,
    reference: np.ndarray,
) -> dict[str, Any]:
    idx = list(index)
    return common.paired_block_bootstrap(
        [rows[i]["date"] for i in idx],
        np.array([rows[i]["outcome"] for i in idx]),
        candidate[idx],
        reference[idx],
    )


def _describe(p: np.ndarray, y: np.ndarray, index: Sequence[int]) -> dict[str, Any]:
    out = study.describe(p, y, index)
    out["favorite_reliability"] = common.favorite_reliability(p[list(index)], y[list(index)])
    return out


def study_row_predictions(
    games: Sequence[dict[str, Any]], rows: list[dict[str, Any]], train: Sequence[int]
) -> dict[str, np.ndarray]:
    """C0_ELO (serving Elo settings) and C1_TUNED (study's frozen setting) predictions, no outcomes of
    later dates involved: both are fit on train rows only."""
    frozen = json.loads(study.FROZEN.read_text(encoding="utf-8"))
    c1 = tuple(float(v) for v in frozen["elo_params"])
    out = {}
    for name, params in (("C0_ELO", STUDY_C0), ("C1_TUNED", c1)):
        out[name], _ = a_predictions(games, rows, train, params)  # type: ignore[arg-type]
    return out


def run_validate() -> None:
    digest = check_spec()
    games = load_games()
    rows = load_rows(games)
    visible = mask_late_outcomes(rows)
    train, validation, _holdout, _meta = split(visible)
    y_vis = outcome_array(visible)
    # Reproduction gate: the original 60 study points must score exactly as study.py recorded them.
    recorded = json.loads(study.FROZEN.read_text(encoding="utf-8"))["elo_params_validation_brier"]
    for point in study.ELO_GRID:
        score = score_point(games, visible, y_vis, train, validation, point)
        if round(score, 6) != recorded[str(point)]:
            raise SystemExit(
                f"reproduction gate failed at {point}: now {score:.6f}, study recorded {recorded[str(point)]}"
            )
    result = freeze(rows, games)
    train, validation, _holdout, meta = split(rows)
    a = result["a"]
    params = tuple(a["params"])
    p_a, _ = a_predictions(games, visible, train, params)  # type: ignore[arg-type]
    p_v5 = np.array([r["p_v5"] for r in rows])
    t, s = result["b"]["threshold"], result["b"]["stretch"]
    p_b = stretch_all(p_v5, t, s)
    comparison_preds = {"A": p_a, "B": p_b, **study_row_predictions(games, visible, train)}
    y_vis = outcome_array(visible)
    validation_vs_v5 = {
        name: {
            "metrics": _describe(p, y_vis, validation),
            "vs_v5": _bootstrap(visible, validation, p, p_v5),
            "label": "in-sample for selection",
        }
        for name, p in comparison_preds.items()
    }
    # Threshold: v5's own, because its training block carries no target_hit_rate / minimum_calls.
    v5 = json.loads(V5_ARTIFACT.read_text(encoding="utf-8"))
    threshold = float(v5["market_models"]["moneyline"]["confidence_threshold"])
    frozen = {
        "spec_sha256": digest,
        "latest_outcome_date_read": result["latest_outcome_date_read"],
        "a": {
            "model_id": "nba-elo-logit-v11",
            "elo_k": params[0],
            "home_advantage": params[1],
            "offseason_regression": params[2],
            "offseason_gap_days": 90,
            "coefficient": a["coefficient"],
            "intercept": a["intercept"],
            "confidence_threshold": threshold,
            "confidence_threshold_source": CONFIDENCE_THRESHOLD_FALLBACK,
            "on_edge": a["on_edge"],
            "edge_axes": a["edge_axes"],
        },
        "b": {
            "model_id": "nba-elo-topband-v5.1",
            "threshold": t,
            "stretch": s,
            "no_validation_gain": result["b"]["no_validation_gain"],
            "stretch_at_upper_bound": result["b"]["stretch_at_upper_bound"],
            "stretch_at_lower_bound": result["b"]["stretch_at_lower_bound"],
        },
    }
    window_of = common.window_of
    preds_rows = [
        {
            "event_id": row["event_id"],
            "date": row["date"],
            "window": window_of(row["date"]),
            "p_v5": row["p_v5"],
            "p_A": float(p_a[i]),
            "p_B": float(p_b[i]),
        }
        for i, row in enumerate(rows)
        if row["date"] <= VALIDATION_END
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    validation_path().write_text(
        json.dumps(
            {
                "spec_sha256": digest,
                "split": meta,
                "a": {k: v for k, v in a.items()},
                "b": result["b"],
                "validation_vs_v5": validation_vs_v5,
                "reproduction_gate": "passed at the original 60 points (6 decimals)",
                "latest_outcome_date_read": result["latest_outcome_date_read"],
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    frozen_path().write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    common.write_jsonl(validation_preds_path(), preds_rows)
    _print_validate(frozen, result, validation_vs_v5)


def _print_validate(frozen: dict[str, Any], result: dict[str, Any], vs: dict[str, Any]) -> None:
    a, b = result["a"], result["b"]
    print(
        f"A params K/HA/reg = {a['params']} validation Brier {a['validation_brier']:.6f} "
        f"edge={a['on_edge']} {a['edge_axes']} gap_to_interior={a['gap_to_nearest_interior_neighbour']}"
    )
    print(
        f"B t={b['threshold']} s={b['stretch']:.4f} validation Brier {b['validation_brier']:.6f} "
        f"(v5 {b['v5_validation_brier']:.6f}) no_gain={b['no_validation_gain']} at_upper_bound={b['stretch_at_upper_bound']}"
    )
    for entry in b["table"]:
        print("  B table", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in entry.items()})
    for name, entry in vs.items():
        d = entry["vs_v5"]["brier"]
        print(
            f"  {name:9s} brier={entry['metrics']['brier']:.5f} d_brier={d['delta']:+.5f} ci95={d['ci95']} "
            f"acc={entry['metrics']['winner_correct']:.4f}"
        )
    print("latest outcome date read:", frozen["latest_outcome_date_read"])


# ---------------------------------------------------------------- the one guarded holdout read


def _reuse_row(a: dict[str, Any]) -> str | None:
    """Which recorded study candidate A's frozen settings equal, if either."""
    params = (a["elo_k"], a["home_advantage"], a["offseason_regression"])
    study_frozen = json.loads(study.FROZEN.read_text(encoding="utf-8"))
    if params == tuple(float(v) for v in study_frozen["elo_params"]):
        return "C1_TUNED"
    if params == STUDY_C0:
        return "C0_ELO"
    return None


def run_holdout() -> None:
    check_spec()
    if holdout_path().exists():
        raise SystemExit("challenger holdout already read once; refusing a second run")
    frozen = json.loads(frozen_path().read_text(encoding="utf-8"))
    games = load_games()
    rows = load_rows(games)
    _train, _validation, holdout, meta = split(rows)
    y = np.array([r["outcome"] for r in rows], dtype=float)
    p_v5 = np.array([r["p_v5"] for r in rows])
    a = frozen["a"]
    params = (a["elo_k"], a["home_advantage"], a["offseason_regression"])
    walk = ft.elo_walk(
        games, k=params[0], home_advantage=params[1], offseason_regression=params[2], gap_days=90
    )
    p_a = np.array(
        [
            1.0
            / (1.0 + np.exp(-(a["intercept"] + a["coefficient"] * common.logit(walk[r["event_id"]]["p"]))))
            for r in rows
        ]
    )
    b = frozen["b"]
    p_b = stretch_all(p_v5, b["threshold"], b["stretch"])
    previous = json.loads(study.HOLDOUT_RESULTS.read_text(encoding="utf-8"))
    reuse = _reuse_row(a)
    read_kind = {"A": f"reused recorded {reuse} row" if reuse else LATE_SPLIT, "B": "first read for B"}
    if reuse:
        # The recorded row stands in for a new read only if A really is that study candidate.
        key = "logit_elo_tuned" if reuse == "C1_TUNED" else "logit_elo"
        recorded = previous["notes"][reuse]["coefficients"]
        if abs(recorded[key] - a["coefficient"]) > 1e-9 or abs(recorded["intercept"] - a["intercept"]) > 1e-9:
            raise SystemExit(
                f"A's coefficients differ from the recorded {reuse} fit; refusing to reuse its row"
            )
    candidates = {"v5": p_v5, "A": p_a, "B": p_b}
    metrics = {name: _describe(p, y, holdout) for name, p in candidates.items()}
    if reuse:
        recorded_row = previous["holdout"][reuse]
        for field in ("brier", "log_loss", "winner_correct"):
            if abs(recorded_row[field] - metrics["A"][field]) > 1e-9:
                raise SystemExit(f"A's holdout {field} differs from the recorded {reuse} row")
    regular = [i for i in holdout if rows[i]["season_type"] == "regular-season"]
    metrics_regular = {name: _describe(p, y, regular) for name, p in candidates.items()}
    comparison: dict[str, Any] = {}
    for name in ("A", "B"):
        entry = _bootstrap(rows, holdout, candidates[name], p_v5)
        entry["read_kind"] = read_kind[name]
        comparison[name] = entry
    newly_read = [name for name in ("A", "B") if name == "B" or not reuse]
    from scipy.stats import norm

    for metric in ("brier", "log_loss"):
        raw = {
            name: float(
                2
                * norm.sf(abs(comparison[name][metric]["delta"]) / max(comparison[name][metric]["se"], 1e-12))
            )
            for name in newly_read
        }
        adjusted = _holm(raw) if raw else {}
        for name in ("A", "B"):
            comparison[name][metric]["p_raw_normal_approx"] = raw.get(name) if name in newly_read else None
            comparison[name][metric]["p_holm_over_newly_read"] = adjusted.get(name)
    comparison["holm_set"] = newly_read
    comparison_regular = {name: _bootstrap(rows, regular, candidates[name], p_v5) for name in ("A", "B")}
    labelled_previous = {
        name: {"label": "previously read (study.py holdout)", **previous["holdout"][name]}
        for name in ("C0_ELO", "C1_TUNED", "A1_PLATT")
    }
    result = {
        "spec_sha256": frozen["spec_sha256"],
        "split": meta,
        "frozen": frozen,
        "read_kind": read_kind,
        "disclosure": (
            "Not blind: v5's qualification block showed its top band before B was designed, and "
            "A's family was read once already. " + (LATE_SPLIT if not reuse else "A reuses a recorded row.")
        ),
        "holdout_counts": {"all": len(holdout), "regular_season": len(regular)},
        "holdout": metrics,
        "holdout_regular_season_only": metrics_regular,
        "vs_v5": comparison,
        "vs_v5_regular_season_only": comparison_regular,
        "previously_read_rows": labelled_previous,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    common.write_jsonl(
        holdout_rows_path(),
        [
            {
                "event_id": rows[i]["event_id"],
                "date": rows[i]["date"],
                "season_type": rows[i]["season_type"],
                "outcome": rows[i]["outcome"],
                "p_v5": float(p_v5[i]),
                "p_A": float(p_a[i]),
                "p_B": float(p_b[i]),
            }
            for i in holdout
        ],
    )
    # The guard file is written last: a crash before this line leaves nothing that blocks a rerun.
    holdout_path().write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name in ("v5", "A", "B"):
        m = metrics[name]
        line = f"{name:3s} n={m['n']} acc={m['winner_correct']:.4f} brier={m['brier']:.5f} ll={m['log_loss']:.5f}"
        if name != "v5":
            d, ll = comparison[name]["brier"], comparison[name]["log_loss"]
            line += f" d_brier={d['delta']:+.5f} ci95={d['ci95']} d_ll={ll['delta']:+.5f} ci95={ll['ci95']}"
        print(line)


# ---------------------------------------------------------------- artifacts and their gates

A_ID = "nba-elo-logit-v11"
B_ID = "nba-elo-topband-v5.1"
V5_ID = "nba-elo-trend-lr-v5"
CONFIG_MODELS = common.REPO / "config" / "models"
RESEARCH_DOC = "docs/research/nba-moneyline-accuracy-2026-11-29.md"


def _dump(payload: dict[str, Any]) -> str:
    """Same layout as config/models/nba-elo-trend-lr-v5.json: sorted keys, two-space indent."""
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _qualification_block(
    name: str, holdout: dict[str, Any], validation: dict[str, Any], verdict: str
) -> dict[str, Any]:
    metrics = holdout["holdout"][name]
    delta = holdout["vs_v5"][name]
    return {
        "qualified": False,
        "framework": "locked_complete_date_60_20_20",
        "market_type": "moneyline",
        "locked_holdout": True,
        "total_predictions": metrics["n"],
        "hit_rate": metrics["winner_correct"],
        "brier_score": metrics["brier"],
        "log_loss": metrics["log_loss"],
        "calibration": metrics["calibration"],
        "expected_calibration_error": metrics["ece"],
        "holdout_brier_vs_v5": {k: delta["brier"][k] for k in ("delta", "ci95")},
        "holdout_log_loss_vs_v5": {k: delta["log_loss"][k] for k in ("delta", "ci95")},
        "holdout_read": holdout["read_kind"][name],
        "validation_brier_vs_v5": validation["validation_vs_v5"][name]["vs_v5"]["brier"]["delta"],
        "verdict": verdict,
        "failures": ["shadow challenger: no prospective evidence yet", "holdout was not blind"],
        "note": "Flat-only shadow challenger; promotion is a separate governed decision.",
    }


def build_a_artifact(
    frozen: dict[str, Any], validation: dict[str, Any], holdout: dict[str, Any], meta: dict[str, Any]
) -> dict[str, Any]:
    from model_prediction.models.learned_market import build_artifact

    a = frozen["a"]
    payload = build_artifact(
        sport="nba",
        model_version=A_ID,
        market_models={
            "moneyline": {
                "feature_names": ["elo_logit_probability"],
                "coefficients": [a["coefficient"]],
                "intercept": a["intercept"],
                "confidence_threshold": a["confidence_threshold"],
                "positive_class": "home",
            }
        },
        training={
            "coefficient_fit": meta["train"],
            "threshold_selection": {**meta["validation"], "note": a["confidence_threshold_source"]},
            "locked_holdout": meta["locked_holdout"],
            "elo_settings_selection": {
                **meta["validation"],
                "grid_points": len(WIDE_GRID),
                "on_edge": a["on_edge"],
                "validation_brier": validation["a"]["validation_brier"],
            },
            "market_inputs_used": False,
            "walk_forward_features": True,
            "spec_sha256": frozen["spec_sha256"],
            "research_doc": RESEARCH_DOC,
        },
        qualification=_qualification_block("A", holdout, validation, "INCONCLUSIVE"),
    )
    # Top-level Elo settings are read by learned_forward (elo_k through the per-artifact K plumbing).
    # offseason_gap_days is deliberately omitted: build_elo already defaults to 90 days, and a
    # top-level offseason_gap_days would also switch TrendEngine to current-season game counting,
    # which changes which early-season games clear minimum_team_history_games compared with v5.
    payload["elo_k"] = a["elo_k"]
    payload["home_advantage"] = a["home_advantage"]
    payload["offseason_regression"] = a["offseason_regression"]
    payload["artifact_hash"] = artifact_hash(payload)
    return payload


def build_b_artifact(
    frozen: dict[str, Any], validation: dict[str, Any], holdout: dict[str, Any], v5: dict[str, Any]
) -> dict[str, Any]:
    import copy

    b = frozen["b"]
    payload = copy.deepcopy(v5)
    payload["model_version"] = B_ID
    payload["parent_model_version"] = V5_ID
    payload["parent_artifact_hash"] = v5["artifact_hash"]
    payload["market_models"]["moneyline"]["calibration"] = {
        "method": "top_band_logit_stretch",
        "threshold": b["threshold"],
        "stretch": b["stretch"],
    }
    payload["qualification"] = _qualification_block("B", holdout, validation, "INCONCLUSIVE")
    payload["training"]["recalibration"] = {
        "stretch_fit": "train rows in the band only, log loss, bounded to [0.25, 4.0]",
        "threshold_choice": "validation Brier over all validation games, ties to the higher threshold",
        "threshold": b["threshold"],
        "stretch": b["stretch"],
        "stretch_at_upper_bound": b["stretch_at_upper_bound"],
        "no_validation_gain": b["no_validation_gain"],
        "table": validation["b"]["table"],
        "spec_sha256": frozen["spec_sha256"],
        "research_doc": RESEARCH_DOC,
    }
    payload["artifact_hash"] = artifact_hash(payload)
    return payload


def _walk_forward_rows(frozen_a: dict[str, Any]) -> dict[str, Any]:
    from model_prediction.features.base import FeatureStore
    from model_prediction.validation import build_walk_forward_rows

    rows = build_walk_forward_rows(
        FeatureStore(common.REPO / "data"),
        "nba",
        elo_k=frozen_a["elo_k"],
        elo_home_advantage=frozen_a["home_advantage"],
        elo_offseason_regression=frozen_a["offseason_regression"],
    )
    return {row.event_id: row for row in rows}


def run_gates(
    a_raw: dict[str, Any], b_raw: dict[str, Any], v5_raw: dict[str, Any], frozen: dict[str, Any]
) -> list[str]:
    """G1-G5. Returns one line per passed gate; raises SystemExit on the first failure."""
    from model_prediction.features.elo_ratings import elo_logit as shared_elo_logit
    from model_prediction.models.learned_market import LearnedMarketArtifact
    from model_prediction.production_registry import compute_artifact_hash

    passed: list[str] = []

    def fail(message: str) -> None:
        raise SystemExit(f"GATE FAILED: {message}")

    # G1: both artifacts load, and the two hash conventions agree.
    a_art, b_art, v5_art = (
        LearnedMarketArtifact(a_raw),
        LearnedMarketArtifact(b_raw),
        LearnedMarketArtifact(v5_raw),
    )
    for name, raw in ((A_ID, a_raw), (B_ID, b_raw), (V5_ID, v5_raw)):
        if compute_artifact_hash(raw) != artifact_hash(raw) or raw["artifact_hash"] != artifact_hash(raw):
            fail(f"G1 hash conventions disagree for {name}")
    passed.append(
        "G1 artifacts load; learned_market.artifact_hash == production_registry.compute_artifact_hash"
    )

    # G2/G3: walk-forward training rows (validation.build_walk_forward_rows at A's settings) carry
    # elo_logit_probability, and A's artifact over those rows reproduces the recorded research predictions.
    wf = _walk_forward_rows(frozen["a"])
    recorded: dict[str, float] = {}
    for row in common.load_jsonl(validation_preds_path()):
        recorded[row["event_id"]] = row["p_A"]
    for row in common.load_jsonl(holdout_rows_path()):
        recorded[row["event_id"]] = row["p_A"]
    worst = 0.0
    for event_id, p_recorded in recorded.items():
        row = wf.get(event_id)
        if row is None:
            fail(f"G2 walk-forward rows lack event {event_id}")
        if row.elo_logit_probability != shared_elo_logit(row.elo_probability):
            fail(f"G2 elo_logit_probability differs from elo_logit(elo_probability) for {event_id}")
        served = a_art.probability("moneyline", {"elo_logit_probability": row.elo_logit_probability})
        worst = max(worst, abs(served - p_recorded))
    if worst > 1e-9:
        fail(f"G2/G3 A's artifact differs from the recorded research predictions by {worst}")
    passed.append(
        f"G2/G3 walk-forward rows at A's settings and A's artifact reproduce {len(recorded)} recorded "
        f"predictions (max abs gap {worst:.2e})"
    )

    # G4: B's artifact over v5's three features equals the stretch of v5's probability and the recorded
    # holdout B predictions; below the band it equals v5's artifact exactly.
    b_cal = b_raw["market_models"]["moneyline"]["calibration"]
    rows_serving = {r["event_id"]: r for r in common.load_jsonl(OUT / "rows_serving.jsonl")}
    recorded_b = {r["event_id"]: r["p_B"] for r in common.load_jsonl(holdout_rows_path())}
    worst, below_band, in_band = 0.0, 0, 0
    for event_id, row in rows_serving.items():
        features = {k: row[k] for k in v5_raw["market_models"]["moneyline"]["feature_names"]}
        p_v5 = v5_art.probability("moneyline", features)
        p_b = b_art.probability("moneyline", features)
        expected = top_band_logit_stretch(p_v5, b_cal["threshold"], b_cal["stretch"])
        if abs(p_b - expected) > 1e-12:
            fail(f"G4 B differs from stretch(v5) for {event_id}")
        if max(p_v5, 1 - p_v5) < b_cal["threshold"]:
            below_band += 1
            if p_b != p_v5:
                fail(f"G4 B differs from v5 below the band for {event_id}")
        else:
            in_band += 1
        if event_id in recorded_b:
            worst = max(worst, abs(p_b - recorded_b[event_id]))
    if worst > 1e-12:
        fail(f"G4 B differs from the recorded holdout predictions by {worst}")
    passed.append(
        f"G4 B == stretch(v5) on {len(rows_serving)} rows ({in_band} in band, {below_band} below and "
        f"identical to v5); matches the recorded holdout predictions (max abs gap {worst:.2e})"
    )

    # G5: B's moneyline block minus calibration equals v5's; B is bound to v5's hash.
    b_block = {k: v for k, v in b_raw["market_models"]["moneyline"].items() if k != "calibration"}
    if b_block != v5_raw["market_models"]["moneyline"]:
        fail("G5 B's moneyline block differs from v5's")
    if b_raw["parent_artifact_hash"] != v5_raw["artifact_hash"] or b_raw["parent_model_version"] != V5_ID:
        fail("G5 B is not bound to v5's artifact hash")
    passed.append("G5 B's moneyline block minus calibration equals v5's; parent_artifact_hash == v5's hash")
    return passed


def run_artifacts() -> None:
    digest = check_spec()
    mode = sys.argv[2] if len(sys.argv) > 2 else ""
    if mode not in ("--check", "--write"):
        raise SystemExit("usage: challengers.py artifacts --check | --write")
    frozen = json.loads(frozen_path().read_text(encoding="utf-8"))
    if frozen["spec_sha256"] != digest:
        raise SystemExit("frozen settings were produced under a different spec")
    validation = json.loads(validation_path().read_text(encoding="utf-8"))
    holdout = json.loads(holdout_path().read_text(encoding="utf-8"))
    v5 = json.loads(V5_ARTIFACT.read_text(encoding="utf-8"))
    a_path, b_path = CONFIG_MODELS / f"{A_ID}.json", CONFIG_MODELS / f"{B_ID}.json"
    if mode == "--check" and a_path.is_file() and b_path.is_file():
        a_raw = json.loads(a_path.read_text(encoding="utf-8"))
        b_raw = json.loads(b_path.read_text(encoding="utf-8"))
    else:
        a_raw = build_a_artifact(frozen, validation, holdout, holdout["split"])
        b_raw = build_b_artifact(frozen, validation, holdout, v5)
    for line in run_gates(a_raw, b_raw, v5, frozen):
        print(line)
    if mode == "--write":
        for path, raw in ((a_path, a_raw), (b_path, b_raw)):
            path.write_text(_dump(raw), encoding="utf-8", newline="\n")
            print("wrote", path, raw["artifact_hash"])
        # Re-read from disk so the gates run against exactly what was written.
        a_raw = json.loads(a_path.read_text(encoding="utf-8"))
        b_raw = json.loads(b_path.read_text(encoding="utf-8"))
        for line in run_gates(a_raw, b_raw, v5, frozen):
            print("after write:", line)


SUBCOMMANDS: dict[str, Callable[[], None]] = {
    "validate": run_validate,
    "holdout": run_holdout,
    "artifacts": run_artifacts,
}

if __name__ == "__main__":
    SUBCOMMANDS[sys.argv[1]]()
