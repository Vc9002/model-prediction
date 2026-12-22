"""Tune, choose and freeze nba-pure-v1 (outputs/nba/pure_prob_v1/RULES.md holds the choosing rules).

  python -m scripts.nba_research.pure_prob_v1.fit choose    # three folds, all candidates, choose table
  python -m scripts.nba_research.pure_prob_v1.fit freeze    # winner refitted through 2024-25, with timestamp

Rows stop at 2025-11-02 here, so nothing in this file can see the comparison window.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import hashlib
import json
import logging
import pickle
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nba_research.overhaul_261221.common import be_polite
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import inputs
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.shape import ScoreDistribution, Shape, fit_shape

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "outputs" / "nba" / "pure_prob_v1"
CACHE = REPO / "data" / "research" / "nba_pure_v1" / "model_fit"
FROZEN = OUT / "frozen.json"
CHOICE = OUT / "choose.json"
FROZEN_ROWS = "frozen_rows.csv.gz"
LAST_DATE = "2025-11-02"  # the comparison window starts the day after
CHOOSE_SEASONS = (2023, 2024, 2025)
FIRST_SCORED = 2019
TIE = 0.0005
WORKERS = 3
CODE_FILES = (
    "centres.py", "shape.py", "model.py", "fit.py", "evaluate.py", "inputs.py", "player_refit.py",
    "shot_form.py",
)  # fmt: skip
# Everything outside this folder that a forecast depends on: the lattice, the ratings and their fitting.
SHARED_FILES = (
    REPO / "scripts" / "nba_research" / "overhaul_261221" / "joint.py",
    REPO / "scripts" / "nba_v10" / "player_fit.py",
    REPO / "src" / "model_prediction" / "features" / "nba_player_ratings.py",
    REPO / "src" / "model_prediction" / "nba_v10_forward.py",
    REPO / "src" / "model_prediction" / "data_sources" / "nba_backfill_box.py",
    REPO / "config" / "models" / "research" / "nba-player-v10.json",
)
_logger = logging.getLogger(__name__)


# ---- rows ------------------------------------------------------------------------------------------------


def swap_strengths(frame: pd.DataFrame, refit: pd.DataFrame) -> pd.DataFrame:
    """`frame` with every column `refit` carries taken from `refit`, matched by event_id."""
    columns = [c for c in refit.columns if c != "event_id"]
    source = refit.assign(event_id=refit["event_id"].astype(str)).set_index("event_id")
    ids = frame["event_id"].astype(str)
    missing = ~ids.isin(source.index)
    if missing.any():
        raise ValueError(
            f"{int(missing.sum())} games have no refitted strengths, first {ids[missing].iloc[0]}"
        )
    taken = source.loc[ids, columns]
    return inputs.check(frame.assign(**{c: taken[c].to_numpy() for c in columns}))


def load_rows(through: str) -> pd.DataFrame:
    """The model's inputs through an ET date, with player strengths refitted season by season."""
    from scripts.nba_research.pure_prob_v1 import player_refit

    frame = inputs.build_history(through)
    refit = player_refit.build_refit(
        through, games=inputs.load_games(through), injuries=inputs.injury_reports()
    )
    return swap_strengths(frame, refit).reset_index(drop=True)


def load_form(through: str, columns: Sequence[str]) -> pd.DataFrame | None:
    """C4's pregame form table, or None for a candidate that uses none."""
    if not columns:
        return None
    from scripts.nba_research.pure_prob_v1 import shot_form

    return shot_form.build_form(through)


def past_rows(frame: pd.DataFrame, form: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The rows and form of the seasons the freeze is fitted on, the same however far the tables reach."""
    past = frame[frame["season"] <= max(CHOOSE_SEASONS)].reset_index(drop=True)
    if form is None:
        return past, None
    lookup = form.set_index(form["event_id"].astype(str))
    return past, lookup.loc[past["event_id"].astype(str)].reset_index(drop=True)


def rows_digest(frame: pd.DataFrame, form: pd.DataFrame | None) -> str:
    """Hash of the values. A longer table may hold the same whole numbers as floats: that is no change."""
    digest = hashlib.sha256()
    for table in (frame, form):
        if table is None:
            continue
        plain = pd.DataFrame(
            {
                c: v.astype(float)
                if pd.api.types.is_numeric_dtype(v)
                else v.astype(object).where(v.notna(), "").astype(str)
                for c, v in table.items()
            }
        )
        digest.update(",".join(map(str, plain.columns)).encode())
        digest.update(pd.util.hash_pandas_object(plain, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def season_counts(frame: pd.DataFrame, usable: np.ndarray) -> dict[str, dict[str, int]]:
    """Games per season, and how many the filter cannot use, so that none goes missing unseen."""
    counts = pd.DataFrame({"season": frame["season"], "games": 1, "unusable": (~usable).astype(int)})
    return {str(s): {k: int(v) for k, v in r.items()} for s, r in counts.groupby("season").sum().iterrows()}


def code_digest() -> dict[str, str]:
    paths = [HERE / name for name in CODE_FILES] + list(SHARED_FILES)
    return {p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


# ---- one fold --------------------------------------------------------------------------------------------


def _system(name: str, form: Sequence[str]) -> ce.System:
    return {s.name: s for s in (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(form))}[name]


def _walk_key(name: str, target: int, frame: pd.DataFrame, usable: np.ndarray, rows: ce.Rows) -> str:
    """Hash of everything the filter reads, so a change anywhere upstream misses the cache."""
    head = f"{name}|{target}|{FIRST_SCORED}|{frame['date_et'].astype(str).str.cat(sep=',')}"
    digest = hashlib.sha256((HERE / "centres.py").read_bytes() + head.encode())
    results = frame[["season", "home_score", "away_score"]].to_numpy(dtype=float)
    for part in (rows.index, rows.value, rows.offset, rows.noise_scale, usable, results):
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()[:24]


def _walk_system(
    job: tuple[str, int, pd.DataFrame, pd.DataFrame, tuple[str, ...]],
) -> tuple[str, int, dict[str, Any]]:
    """Tune one filter on seasons before `target`, then forecast every game through `target`."""
    name, target, frame, d, form = job
    be_polite()
    system = _system(name, form)
    rows, usable = ce.build_rows(system, d, frame, {}), d["usable"].to_numpy()
    path = CACHE / f"{_walk_key(name, target, frame, usable, rows)}.pkl"
    if path.exists():
        return name, target, pickle.loads(path.read_bytes())
    settings = ce.tune(system, frame, d, range(FIRST_SCORED, target))
    mean, variance, _ = ce.run_filter(
        system,
        [settings],
        rows,
        frame,
        usable,
        ce.score_matrix(system, frame),
    )
    out = {"settings": settings, "mean": mean[0], "variance": variance[0]}
    CACHE.mkdir(parents=True, exist_ok=True)
    spare = path.with_suffix(f".{os.getpid()}.tmp")
    spare.write_bytes(pickle.dumps(out))
    spare.replace(path)
    return name, target, out


def c1_share(parts: dict[str, dict[str, Any]], y: np.ndarray, past: np.ndarray) -> tuple[float, float]:
    """Least-squares weight of C1 against C2 per market, on earlier games only."""
    out = []
    for j, name in enumerate(("C1_margin", "C1_total")):
        one, two = parts[name]["mean"][past, 0], parts["C2"]["mean"][past, j]
        apart = one - two
        out.append(float(np.clip(apart @ (y[past, j] - two) / (apart @ apart), 0.0, 1.0)))
    return out[0], out[1]


def _distribution(shape: Shape, c: md.Centres, facts: np.ndarray, rows: np.ndarray) -> ScoreDistribution:
    return ScoreDistribution(
        shape, c.mean[rows, 0], c.mean[rows, 1], c.variance[rows, 0], c.variance[rows, 1], facts[rows]
    )


def _finish(
    job: tuple[str, int, dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]],
) -> dict[str, Any]:
    """Weights, widths and shape of one candidate for one target season, from earlier seasons only."""
    candidate, target, parts, y, season, usable, facts, form = job
    be_polite()
    past = usable & (season >= FIRST_SCORED) & (season < target)
    share = c1_share(parts, y, past) if candidate == "C3" else (1.0, 1.0)
    spec = md.Spec(
        candidate,
        {name: parts[name]["settings"] for name in md.system_names(candidate)},
        share,
        form if candidate == "C4" else (),
    )
    c = md.combine(spec, {n: (parts[n]["mean"], parts[n]["variance"]) for n in spec.settings})

    def shape_on(rows: np.ndarray, per_game: bool) -> Shape:
        return fit_shape(
            y[rows, 0], y[rows, 1], c.mean[rows, 0], c.mean[rows, 1], c.variance[rows, 0],
            c.variance[rows, 1], facts[rows], [per_game] * facts.shape[1],
        )  # fmt: skip

    before, last = past & (season < target - 1), past & (season == target - 1)
    trial = {
        per_game: float(
            _distribution(shape_on(before, per_game), c, facts, last).log_pmf(y[last, 0], y[last, 1]).mean()
        )
        for per_game in (False, True)
    }
    per_game = trial[True] > trial[False]
    return {
        "candidate": candidate,
        "target": target,
        "spec": spec,
        "shape": shape_on(past, per_game),
        "width_trial": {"constant": trial[False], "per_game": trial[True]},
        "centres": c,
    }


def fit_targets(
    frame: pd.DataFrame,
    targets: Iterable[int],
    candidates: Sequence[str],
    form: pd.DataFrame | None = None,
    form_columns: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], pd.DataFrame, np.ndarray]:
    """Every (candidate, target season) fitted on earlier seasons; also the derived rows and the scores."""
    inputs.check(frame)
    d = ce.derive(frame, ce.Memory())
    d = md.with_form(d, frame, form, form_columns)
    names = sorted({n for c in candidates for n in md.system_names(c)})
    season = frame["season"].to_numpy(dtype=int)
    y = ce.score_matrix(ce.C2, frame)
    usable = d["usable"].to_numpy()
    counts = season_counts(frame, usable)
    _logger.info("games per season: %s", counts)
    if not usable[season >= FIRST_SCORED + 1].all() or not np.isfinite(y).all():
        raise ValueError(f"a scored season holds a game the model cannot forecast or without score: {counts}")
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    jobs = []
    # Longest first, so three workers finish together.
    for target in sorted(targets, reverse=True):
        keep = season <= target
        jobs += [
            (n, target, frame[keep], d[keep], form_columns)
            for n in sorted(names, key=lambda n: n.startswith("C1"))
        ]
    walked: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for name, target, part in pool.map(_walk_system, jobs):
            _logger.info("%s for %s: %s", name, target, {k: round(v, 3) for k, v in part["settings"].items()})
            walked.setdefault(target, {})[name] = part
        finishing = []
        for target, parts in walked.items():
            keep = season <= target
            finishing += [
                (c, target, parts, y[keep], season[keep], usable[keep], facts[keep], form_columns)
                for c in candidates
            ]
        done = list(pool.map(_finish, finishing))
    return done, d, y


# ---- choosing --------------------------------------------------------------------------------------------


def pick(scores: dict[str, float]) -> str:
    """The simplest candidate within TIE of the best mean log likelihood."""
    best = max(scores.values())
    return next(c for c in md.CANDIDATES if c in scores and scores[c] >= best - TIE)


def choose(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    form: pd.DataFrame | None = None,
    form_columns: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Score every candidate on the choose seasons. Returns the summary and the per-game rows."""
    from scripts.nba_research.pure_prob_v1 import evaluate

    done, d, _ = fit_targets(frame, CHOOSE_SEASONS, candidates, form, form_columns)
    season = frame["season"].to_numpy(dtype=int)
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    rows: dict[str, list[pd.DataFrame]] = {c: [] for c in candidates}
    folds = []
    for fit in sorted(done, key=lambda f: f["target"]):
        at = np.flatnonzero(season == fit["target"])
        distribution = _distribution(fit["shape"], fit["centres"], facts, at)
        rows[fit["candidate"]].append(
            evaluate.game_rows(frame.iloc[at], distribution).assign(season=fit["target"])
        )
        folds.append(
            {
                "candidate": fit["candidate"],
                "target": fit["target"],
                "spec": fit["spec"].to_dict(),
                "shape": fit["shape"].to_dict(),
                "width_trial": fit["width_trial"],
            }
        )
    games = {c: pd.concat(r, ignore_index=True) for c, r in rows.items()}
    table = {
        c: {"all": evaluate.measures(g)}
        | {str(s): evaluate.measures(g[g["season"] == s]) for s in CHOOSE_SEASONS}
        for c, g in games.items()
    }
    winner = pick({c: t["all"]["log_likelihood"] for c, t in table.items()})
    summary = {
        "made_utc": datetime.now(UTC).isoformat(),
        "rows_sha256": rows_digest(frame, form),
        "code_sha256": code_digest(),
        "games_per_season": season_counts(frame, d["usable"].to_numpy()),
        "candidates": list(candidates),
        "winner": winner,
        "table": table,
        "winner_minus_other": {
            c: evaluate.difference(games[winner], g) for c, g in games.items() if c != winner
        },
        "folds": folds,
    }
    return summary, games


def check_choice(choice: dict[str, Any], frame: pd.DataFrame, form: pd.DataFrame | None) -> None:
    """Raise unless the choice was made between all candidates, on these rows and with this code."""
    if missing := [c for c in md.CANDIDATES if c not in choice["table"]]:
        raise ValueError(f"nothing can be frozen before {missing} is scored too")
    if choice["rows_sha256"] != rows_digest(frame, form) or choice["code_sha256"] != code_digest():
        raise ValueError("rows or code changed since the choice was made: choose again")


def freeze(
    frame: pd.DataFrame,
    winner: str,
    form: pd.DataFrame | None = None,
    form_columns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """The winner's settings and shape, fitted on every season through 2024-25 and nothing later."""
    # The season after the last fitted one is the target; its own games are left out altogether.
    past, form = past_rows(frame, form)
    done, d, _ = fit_targets(past, [max(CHOOSE_SEASONS) + 1], [winner], form, form_columns)
    fit = done[0]
    return {
        "version": md.VERSION,
        "frozen_utc": datetime.now(UTC).isoformat(),
        "fitted_through_season": max(CHOOSE_SEASONS),
        "games": len(past),
        "games_per_season": season_counts(past, d["usable"].to_numpy()),
        "rows_sha256": rows_digest(past, form),
        "code_sha256": code_digest(),
        "width_trial": fit["width_trial"],
        "spec": fit["spec"].to_dict(),
        "shape": fit["shape"].to_dict(),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["choose", "freeze"])
    parser.add_argument(
        "--rows", type=Path, help="development only: a pickled table instead of the real rows"
    )
    parser.add_argument("--candidates", nargs="+", default=list(md.CANDIDATES), choices=md.CANDIDATES)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    be_polite()
    if args.rows and args.out.resolve() == OUT.resolve():
        parser.error("--rows is for development: give another --out")
    if FROZEN.exists() and args.out.resolve() == OUT.resolve():
        parser.error(f"{FROZEN} exists: the choice is already frozen")
    frame = pd.read_pickle(args.rows) if args.rows else load_rows(LAST_DATE)
    if (frame["date_et"].astype(str) > LAST_DATE).any():
        raise ValueError("rows reach into the comparison window")
    candidates = [c for c in md.CANDIDATES if c in args.candidates]
    form_columns = md.FORM_MEASURES if "C4" in candidates else ()
    form = load_form(LAST_DATE, form_columns)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "choose":
        summary, games = choose(frame, candidates, form, form_columns)
        (args.out / CHOICE.name).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        for c, g in games.items():
            g.to_csv(args.out / f"choose_rows_{c}.csv.gz", index=False)
        for c, t in summary["table"].items():
            _logger.info("%s %s", c, {k: round(v, 4) for k, v in t["all"].items() if isinstance(v, float)})
        _logger.info("winner %s; winner minus other %s", summary["winner"], summary["winner_minus_other"])
        return
    choice = json.loads((args.out / CHOICE.name).read_text(encoding="utf-8"))
    check_choice(choice, frame, form)
    if choice["winner"] != "C4":  # the read builds form only for a winner that uses it
        form, form_columns = None, ()
    frozen = freeze(frame, choice["winner"], form, form_columns)
    past, past_form = past_rows(frame, form)
    if past_form is not None:
        past = past.merge(past_form.drop(columns=["date_et", "season"]), on="event_id", validate="1:1")
    past.to_csv(args.out / FROZEN_ROWS, index=False)
    (args.out / FROZEN.name).write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8")
    _logger.info("frozen %s", frozen["spec"])


if __name__ == "__main__":
    main()
