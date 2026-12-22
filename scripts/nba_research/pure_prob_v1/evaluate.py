"""Accuracy measures of nba-pure-v1 and the single read of the comparison window.

  python -m scripts.nba_research.pure_prob_v1.evaluate dry-run          # whole path on 2024-25, stand-ins
  python -m scripts.nba_research.pure_prob_v1.evaluate read --go --manifest-sha256 <hash>    # once

The window 2025-11-03 .. 2026-12-03 has been read by many earlier studies: it is a comparison, not a blind
test. The saved baselines must reproduce their published numbers before this model's figures are computed.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.pure_prob_v1.shape import ScoreDistribution

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "outputs" / "nba" / "pure_prob_v1"
BASELINE = REPO / "outputs" / "nba" / "overhaul_261221" / "final_rows.csv.gz"
WINDOW = ("2025-11-03", "2026-12-03")
SEALED_FROM = pd.Timestamp("2026-12-04T00:00Z")
SHARES = (0.5, 0.8, 0.9)
DRAWS = 4000
BASELINES = ("O1", "champion", "main")
FORECASTS = ("p_home", "margin_point", "total_point", "log_pmf")
# Published numbers the saved columns must give back: (measure, value, games). O1's come from the old study's
# table of games with both a spread and a total line, the champion's from every game it forecast.
BARS = {
    "O1": (
        ("brier", 0.2039, 1543),
        ("margin_mae", 11.110, 1543),
        ("total_mae", 14.772, 1543),
        ("log_likelihood", -7.6950, 1543),
    ),
    "champion": (("brier", 0.2027, 1550), ("margin_mae", 11.081, 1550), ("total_mae", 14.992, 1439)),
}
_logger = logging.getLogger(__name__)


# ---- per-game losses and their summary -------------------------------------------------------------------


def game_rows(frame: pd.DataFrame, distribution: ScoreDistribution) -> pd.DataFrame:
    """One row per game: forecast, result and what each measure needs."""
    home, away = frame["home_score"].to_numpy(dtype=float), frame["away_score"].to_numpy(dtype=float)
    margin, total = home - away, home + away
    margin_mean, margin_sd = distribution.margin_moments()
    total_mean, total_sd = distribution.total_moments()
    out = pd.DataFrame(
        {
            "event_id": frame["event_id"].astype(str).to_numpy(),
            "date_et": frame["date_et"].astype(str).to_numpy(),
            "margin": margin,
            "total": total,
            "p_home": distribution.p_home,
            "margin_point": margin_mean,
            "total_point": total_mean,
            "margin_sd": margin_sd,
            "total_sd": total_sd,
            "log_pmf": distribution.log_pmf(margin, total),
        }
    )
    for which, actual in (("margin", margin), ("total", total)):
        for share in SHARES:
            low, high = distribution.interval(which, share)
            out[f"{which}_in{share:.0%}"] = (low <= actual) & (actual <= high)
    return out


def losses(g: pd.DataFrame) -> pd.DataFrame:
    """Per-game losses; a missing forecast stays missing."""
    won = (g["margin"] > 0).astype(float)
    p = g["p_home"].clip(1e-9, 1 - 1e-9)
    return pd.DataFrame(
        {
            "brier": (g["p_home"] - won) ** 2,
            "log_loss": -np.where(won == 1, np.log(p), np.log(1 - p)),
            "winner_right": ((g["p_home"] > 0.5) == (won == 1)).astype(float).where(g["p_home"].notna()),
            "margin_mae": (g["margin"] - g["margin_point"]).abs(),
            "total_mae": (g["total"] - g["total_point"]).abs(),
            "log_likelihood": g["log_pmf"].where(np.isfinite(g["log_pmf"])),
        },
        index=g.index,
    )


def reliability(g: pd.DataFrame, bins: int = 10) -> list[dict[str, float]]:
    """Mean forecast against home-win share in equal-width bins of the forecast."""
    at = np.minimum((g["p_home"].to_numpy() * bins).astype(int), bins - 1)
    won = (g["margin"] > 0).to_numpy(dtype=float)
    return [
        {
            "games": int((at == b).sum()),
            "forecast": float(g["p_home"].to_numpy()[at == b].mean()),
            "won": float(won[at == b].mean()),
        }
        for b in range(bins)
        if (at == b).any()
    ]


def measures(g: pd.DataFrame) -> dict[str, Any]:
    """Every measure of DESIGN.md that needs no line."""
    out: dict[str, Any] = {"games": len(g)}
    lost = losses(g)
    out |= {k: float(v) for k, v in lost.mean().items()}
    out["forecast_games"] = {k: int(v) for k, v in lost.notna().sum().items()}
    # A result the distribution calls impossible is a fault, never something to average away.
    out["impossible_results"] = int(np.isneginf(g["log_pmf"]).sum())
    if out["impossible_results"]:
        out["log_likelihood"] = float("-inf")
    for which in ("margin", "total"):
        error = g[f"{which}_point"] - g[which]
        out[f"{which}_rmse"] = float(np.sqrt((error**2).mean()))
        out[f"{which}_bias"] = float(error.mean())
        for share in SHARES:
            column = f"{which}_in{share:.0%}"
            if column in g:
                out[column] = float(g[column].mean())
    out["reliability"] = reliability(g[g["p_home"].notna()])
    return out


def _day_bootstrap(values: np.ndarray, days: np.ndarray, draws: int = DRAWS) -> tuple[float, float]:
    """95% interval of a mean when whole days are drawn, since a day's games share the same ratings."""
    _, at = np.unique(days, return_inverse=True)
    sums, counts = np.bincount(at, weights=values), np.bincount(at)
    drawn = np.random.default_rng(20261221).integers(0, len(sums), size=(draws, len(sums)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def difference(ours: pd.DataFrame, other: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Ours minus other, each measure on the games both forecast, with day-block 95% intervals.

    This, not two calls of `measures`, is what compares two models: a baseline may lack some games.
    """
    if (ours["event_id"].to_numpy() != other["event_id"].to_numpy()).any():
        raise ValueError("the two tables hold different games")
    a, b = losses(ours.reset_index(drop=True)), losses(other.reset_index(drop=True))
    days = ours["date_et"].to_numpy()
    out = {}
    for name in a.columns:
        gap = (a[name] - b[name]).to_numpy(dtype=float)
        ok = np.isfinite(gap)
        if not ok.any():
            continue
        if name == "log_likelihood":
            # `losses` blanks an impossible result. Ours must sink the average, never drop out of it.
            ours_off, other_off = (int(np.isneginf(t["log_pmf"]).sum()) for t in (ours, other))
            if ours_off or other_off:
                out["impossible_results"] = {"ours": ours_off, "other": other_off}
            if ours_off:
                out[name] = dict.fromkeys(("ours", "difference", "low", "high"), float("-inf"))
                continue
        low, high = _day_bootstrap(gap[ok], days[ok])
        out[name] = {
            "games": int(ok.sum()),
            "ours": float(a[name][ok].mean()),
            "other": float(b[name][ok].mean()),
            "difference": float(gap[ok].mean()),
            "low": low,
            "high": high,
        }
    return out


# ---- the comparison --------------------------------------------------------------------------------------


def baseline_rows(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """A saved forecast in the column names of `game_rows`."""
    out = table[["event_id", "date_et", "margin", "total"]].copy()
    for column in FORECASTS:
        out[column] = pd.to_numeric(table[f"{name}.{column}"], errors="coerce")
    return out


def check_bars(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Raise unless the saved baselines give back their published numbers. The error names no figure."""
    seen: dict[str, dict[str, float]] = {}
    lined = table[["line.margin_point", "line.total_point"]].notna().all(axis=1)
    for name, bars in BARS.items():
        loss = losses(baseline_rows(table, name))
        if name == "O1":
            loss = loss[lined]
        for measure, value, games in bars:
            got, n = float(loss[measure].mean()), int(loss[measure].notna().sum())
            seen.setdefault(name, {})[measure] = got
            digits = 3 if measure.endswith("_mae") else 4
            if n != games or abs(got - value) > 0.51 * 10**-digits:
                raise ValueError(f"{name} {measure} does not give back its published value and game count")
    return seen


def shared_games(others: dict[str, pd.DataFrame]) -> np.ndarray:
    """Games on which every saved model has each forecast it makes at all (some never made one)."""
    has = [g[c].notna().to_numpy() for g in others.values() for c in FORECASTS if g[c].notna().any()]
    return np.logical_and.reduce(has)


def compare(
    ours: pd.DataFrame, distribution: ScoreDistribution, table: pd.DataFrame, names: tuple[str, ...]
) -> dict[str, Any]:
    """Every measure of the design. `table` rows are in the order of `ours`.

    Models stand side by side only on the games all of them forecast; each pair also gets its own shared
    games, with their count beside every measure.
    """
    others = {name: baseline_rows(table, name) for name in names}
    same = shared_games(others)
    out: dict[str, Any] = {
        "shared games": {"games": int(same.sum()), "nba-pure-v1": measures(ours[same])}
        | {name: measures(g[same]) for name, g in others.items()},
        "every game, nba-pure-v1 alone": measures(ours),
    }
    for name, other in others.items():
        out[f"nba-pure-v1 minus {name}"] = difference(ours, other)
    # Lines enter here and only here: as thresholds asked of the finished distribution.
    line = {
        "cover": pd.to_numeric(table["x_margin"], errors="coerce").to_numpy(dtype=float),
        "over": pd.to_numeric(table["x_total"], errors="coerce").to_numpy(dtype=float),
    }
    for kind, column, result in (("cover", "p_cover", "margin"), ("over", "p_over", "total")):
        x = line[kind]
        known = np.isfinite(x)
        asked = np.where(known, x, 0.5)
        # The saved margin threshold is points the home team must win by, the other sign of a betting line.
        chance = distribution.p_cover(-asked) if kind == "cover" else distribution.p_over(asked)
        actual = ours[result].to_numpy()
        saved = {
            name: pd.to_numeric(table[f"{name}.{column}"], errors="coerce").to_numpy(dtype=float)
            for name in names
        }
        saved = {name: p for name, p in saved.items() if np.isfinite(p).any()}
        decided = known & (actual != x) & np.logical_and.reduce([np.isfinite(p) for p in saved.values()])
        hit = (actual > x).astype(float)
        out[f"{kind} Brier (reported, never tuned on)"] = {"games": int(decided.sum())} | {
            name: float(((p - hit) ** 2)[decided].mean())
            for name, p in ({"nba-pure-v1": chance.p_no_push} | saved).items()
        }
    return out


def _matched(table: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Positions in `rows` of the table's games, in the table's order; each must be there exactly once."""
    where = pd.Series(np.arange(len(rows)), index=rows["event_id"].astype(str))
    ids = table["event_id"].astype(str)
    if ids.duplicated().any() or where.index.duplicated().any():
        raise ValueError("a game appears twice")
    missing = ~ids.isin(where.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} comparison games have no row, first {ids[missing].iloc[0]}")
    return where.loc[ids].to_numpy()


def _check_scores(table: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Both teams' scores must be those behind the saved baselines: the margin alone can hide a change."""
    games = rows.iloc[_matched(table, rows)]
    home, away = games["home_score"].to_numpy(dtype=float), games["away_score"].to_numpy(dtype=float)
    saved = table[["margin", "total"]].to_numpy(dtype=float)
    wrong = (np.column_stack([home - away, home + away]) != saved).any(axis=1)
    if wrong.any():
        first = table["event_id"].astype(str)[wrong].iloc[0]
        raise RuntimeError(f"{int(wrong.sum())} final scores differ from the saved baselines, first {first}")


def _walk(
    frozen: dict[str, Any], rows: pd.DataFrame, form: pd.DataFrame | None, wanted: pd.DataFrame
) -> tuple[pd.DataFrame, ScoreDistribution]:
    """The frozen model walked through `rows`, cut to the wanted games in their order."""
    from scripts.nba_research.pure_prob_v1.model import PureModel, Spec
    from scripts.nba_research.pure_prob_v1.shape import Shape

    model = PureModel(Spec.from_dict(frozen["spec"]), Shape.from_dict(frozen["shape"]))
    frame, forecast = model.walk(rows, form)
    at = _matched(wanted, frame)
    return frame.iloc[at].reset_index(drop=True), forecast.distribution.take(at)


def _write(name: str, rows: pd.DataFrame, result: dict[str, Any]) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    rows.to_csv(OUT / f"{name}_rows.csv.gz", index=False)
    for key, value in result.items():
        _logger.info("%s: %s", key, value)


def dry_run(frozen_path: Path) -> None:
    """The whole comparison on 2024-25. The model was fitted on these games, so the figures mean nothing."""
    from scripts.nba_research.pure_prob_v1 import fit

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frame = fit.load_rows(fit.LAST_DATE)
    table = frame[frame["season"] == 2025][["event_id", "date_et", "home_score", "away_score"]].reset_index()
    table["margin"] = table["home_score"] - table["away_score"]
    table["total"] = table["home_score"] + table["away_score"]
    rng = np.random.default_rng(1)
    table["x_margin"] = np.round(2 * rng.normal(2, 6, len(table))) / 2
    table["x_total"] = np.round(2 * rng.normal(226, 8, len(table))) / 2
    stand_in = {"p_home": 0.55, "margin_point": 2.0, "total_point": 226.0, "log_pmf": -8.0}
    for name in BASELINES:
        for column, value in (stand_in | {"p_cover": 0.5, "p_over": 0.5}).items():
            table[f"{name}.{column}"] = value
    games, distribution = _walk(frozen, frame, fit.load_form(fit.LAST_DATE, frozen["spec"]["form"]), table)
    ours = game_rows(games, distribution)
    _write(
        "dry_run", ours, {"warning": "in-sample rehearsal"} | compare(ours, distribution, table, BASELINES)
    )


def read_window(manifest_sha256: str) -> None:
    """The one read. Everything that can fail is checked before the marker, and none of it shows a result."""
    from scripts.nba_research.pure_prob_v1 import fit, freeze_manifest

    marker = OUT / "comparison_started.json"
    if marker.exists():
        raise RuntimeError(f"{marker} exists: the window has been read")
    frozen = json.loads(fit.FROZEN.read_text(encoding="utf-8"))
    if frozen["code_sha256"] != fit.code_digest():
        raise RuntimeError("the code changed after the freeze")
    route = freeze_manifest.approve(manifest_sha256)
    table = pd.read_csv(BASELINE, dtype={"event_id": str}, low_memory=False)
    if (pd.to_datetime(table["tip"], utc=True) >= SEALED_FROM).any():
        raise RuntimeError("the baseline table reaches into the sealed days")
    bars = check_bars(table)
    rows, form = fit.load_rows(WINDOW[1]), fit.load_form(WINDOW[1], frozen["spec"]["form"])
    if fit.rows_digest(*fit.past_rows(rows, form)) != frozen["rows_sha256"]:
        raise RuntimeError("the rows of the fitted seasons are not the ones the model was frozen on")
    _check_scores(table, rows)
    games, distribution = _walk(frozen, rows, form, table)
    with marker.open("x", encoding="utf-8") as out:
        out.write(json.dumps({"started_utc": datetime.now(UTC).isoformat(), "approval": route}) + "\n")
    ours = game_rows(games, distribution)
    head = {
        "label": "comparison on an already-read window, not a blind test",
        "read_utc": datetime.now(UTC).isoformat(),
        "approval": route,
        "saved baselines reproduced": bars,
    }
    _write("comparison", ours, head | compare(ours, distribution, table, BASELINES))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dry-run", "read"])
    parser.add_argument("--go", action="store_true", help="@Chief has said go")
    parser.add_argument(
        "--manifest-sha256", help="read: hash of FROZEN_MANIFEST.json, or `committed` if git holds the freeze"
    )
    parser.add_argument("--frozen", type=Path, default=OUT / "frozen.json")
    args = parser.parse_args()
    if args.command == "dry-run":
        dry_run(args.frozen)
    elif args.go and args.manifest_sha256:
        read_window(args.manifest_sha256)
    else:
        parser.error("the comparison is read once, only with --go and --manifest-sha256")


if __name__ == "__main__":
    main()
