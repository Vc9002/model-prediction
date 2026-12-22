"""nba-pure-v1 item P: player strengths whose fitted inputs come from earlier seasons only.

``nba-player-v10.json``'s box prior, minutes model and play-chance table were fitted on every game
before 2025-11-03, so 2022-23 .. 2024-25 saw their own results through them. Here each target season
gets its own fit on earlier seasons only, using ``scripts/nba_v10/player_fit.py``'s own fit code,
and is then walked point in time.

* Target season 2018 (2017-18) .. 2025: fit games are those with ``season_year`` below the target.
  2018 has only the 2016-17 warm-up season to fit on. 2017 has nothing earlier and gets no rows.
* 2026 and 2027: fit on every game before 2025-11-03, which reproduces the artifact (``--check``).
* Half-lives (730 d margin, 365 d total) and ridge (30) stay at the artifact's values. They were
  picked on all seasons before 2025-11-03, so that much hindsight remains.
* Official injury reports start 2021-10. Targets up to 2022 have no earlier report to fit a
  play-chance table on, so they use ``exavail`` only (``injury_known`` False): the table knows
  nothing about "out", and applying it to reports would give listed-out players a normal chance.

``build_refit(through)`` returns one row per game up to and including ET date ``through``.
``S_*``/``U_*`` are the ``avail`` values when the report covers both teams, else ``exavail``.
Unplayed games (no box, 0-0) in ``games`` get a row and never update the state. No line, price or
line-trained number is read; ``oracle`` is never computed.

  python scripts/nba_research/pure_prob_v1/player_refit.py --check     # artifact reproduction
  python scripts/nba_research/pure_prob_v1/player_refit.py --compare   # choose seasons, old vs refit
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _path in (str(REPO / "scripts" / "nba_v10"), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import player_fit as pf

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    GameBox,
    InjuryReportIndex,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    by_date,
    game_features,
    load_box_games,
)

# Data lives in the shared checkout (untracked), wherever this file is run from.
DATA_ROOT = pf.PLAYER.parents[1]  # E:/MP/data/research
CACHE_DIR = DATA_ROOT / "nba_pure_v1" / "player_refit"

FIRST_TARGET = 2018
ARTIFACT_SEASON = 2026  # this season and later: the artifact's own fit window
WARMUP_START = "2016-10-01"
MARGIN_H, TOTAL_H, RIDGE = 730.0, 365.0, 30.0
CHOOSE_SEASONS = (2023, 2024, 2025)
STRENGTHS = ("S_home", "S_away", "U_home", "U_away")
COLUMNS = (
    "event_id",
    *STRENGTHS,
    *(f"{k}_exavail" for k in STRENGTHS),
    "injury_known",
    "eff_base",
    "pace_base",
    "poss_hat",
    "total_const",
)


class Fits:
    """One target season's fitted inputs."""

    def __init__(self, minutes: MinutesModel, priors: dict[float, BoxPrior]) -> None:
        self.minutes = minutes
        self.priors = priors

    @property
    def has_report_table(self) -> bool:
        return any(key.startswith("out|") for key in self.minutes.p_play)


def fit_games(games: Sequence[GameBox], target: int) -> list[GameBox]:
    """The games a fit for ``target`` may see."""
    if target >= ARTIFACT_SEASON:
        return [g for g in games if g.date < pf.VAL_START]
    return [g for g in games if g.season_year < target]


def _fingerprint(games: Sequence[GameBox]) -> str:
    digest = hashlib.sha256()
    for g in games:
        digest.update(repr(g).encode())
    return digest.hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "absent"


def _code_sha() -> str:
    from model_prediction.features import nba_player_ratings as ratings

    return hashlib.sha256(
        "".join(_file_sha(Path(p)) for p in (__file__, pf.__file__, ratings.__file__)).encode()
    ).hexdigest()


@contextlib.contextmanager
def _redirected(**values: Any) -> Iterator[None]:
    """Point ``player_fit``'s module globals somewhere else, so its fit code runs unedited and
    never writes under ``data/research/nba_v10``."""
    saved = {name: getattr(pf, name) for name in values}
    try:
        for name, value in values.items():
            setattr(pf, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(pf, name, value)


def fit_season(games: Sequence[GameBox], target: int, cache_dir: Path = CACHE_DIR) -> Fits:
    """``player_fit.py fit-minutes`` + ``fit-box`` on the games before ``target``."""
    past = fit_games(games, target)
    if not past:
        raise ValueError(f"no games before season {target} to fit on")
    key = hashlib.sha256((_fingerprint(past) + _file_sha(pf.INJURIES) + _code_sha()).encode()).hexdigest()
    out = cache_dir / f"fits_{min(target, ARTIFACT_SEASON)}"
    stamp = out / "key.txt"
    if not (stamp.exists() and stamp.read_text(encoding="utf-8") == key):
        out.mkdir(parents=True, exist_ok=True)
        stamp.unlink(missing_ok=True)
        first_modelled = any(g.date >= pf.MODEL_START for g in past)
        with (
            _redirected(
                FITS=out,
                HALF_LIVES=(TOTAL_H, MARGIN_H),
                MODEL_START=pf.MODEL_START if first_modelled else WARMUP_START,
                load_box_games=lambda *_a, **_k: list(past),
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            pf.cmd_fit_minutes()
            pf.cmd_fit_box()
        stamp.write_text(key, encoding="utf-8")
    minutes = json.loads((out / "minutes.json").read_text(encoding="utf-8"))["minutes_model"]
    priors = {
        h: BoxPrior.from_dict(json.loads((out / f"box_h{int(h)}.json").read_text(encoding="utf-8"))["prior"])
        for h in (MARGIN_H, TOTAL_H)
    }
    return Fits(MinutesModel.from_dict(minutes), priors)


class _Reports:
    """The research report index before the holdout date, the caller's source from then on."""

    def __init__(self, past: InjuryReportIndex | None, live: Any) -> None:
        self.past, self.live = past, live

    def _for(self, game_date: str) -> Any:
        return self.past if game_date < HOLDOUT_START else self.live

    def covers(self, game_date: str) -> bool:
        source = self._for(game_date)
        return source is not None and source.covers(game_date)

    def team_report(self, game_date: str, *args: Any) -> Any:
        return self._for(game_date).team_report(game_date, *args)


def unplayed(game: GameBox) -> bool:
    return not game.players and game.home_score == 0 and game.away_score == 0


def walk_seasons(
    games: Sequence[GameBox], targets: set[int], fits: Fits, injuries: Any
) -> list[dict[str, Any]]:
    """Rows for the games of ``targets``, rated with ``fits``. ``games`` is the whole history."""
    days = list(by_date(games))
    wanted = [day for day, day_games in days if any(g.season_year in targets for g in day_games)]
    if not wanted:
        return []
    states = {
        "m": PlayerLayerState(
            RatingParams(MARGIN_H, (RIDGE,), (math.inf,)), fits.priors[MARGIN_H], fits.minutes
        ),
        "t": PlayerLayerState(
            RatingParams(TOTAL_H, (math.inf,), (RIDGE,)), fits.priors[TOTAL_H], fits.minutes
        ),
    }
    # No LATE_TIPS shift (inputs.py): the four games with a 12 h late feed tip are 2020-02-24 to
    # 2020-03-01, before reports start (2021-10), and the tip time only sets the report cutoff.
    use_reports = injuries if fits.has_report_table else None
    out: list[dict[str, Any]] = []
    for day, day_games in days:
        if day > wanted[-1]:
            break
        live = any(g.season_year in targets for g in day_games)
        for state in states.values():
            state.begin_day(day, solve=live)
        for game in day_games:
            if game.season_year in targets:
                margin = game_features(states["m"], game, use_reports)
                total = game_features(states["t"], game, use_reports)
                out.append(_row(margin, total))
        played = [g for g in day_games if not unplayed(g)]
        for state in states.values():
            state.add_games(played)
    return out


def _row(margin: dict[str, Any], total: dict[str, Any]) -> dict[str, Any]:
    """``S`` from the margin state, ``U`` and the total constant from the total state."""
    row: dict[str, Any] = {"event_id": margin["event_id"]}
    known = all(f["variants"].get("avail", {}).get("reason", "absent") is None for f in (margin, total))
    for source, keys in ((margin, STRENGTHS[:2]), (total, STRENGTHS[2:])):
        ex = source["variants"]["exavail"]
        best = source["variants"]["avail"] if known else ex
        for key in keys:
            row[key] = best.get(key, math.nan)
            row[f"{key}_exavail"] = ex.get(key, math.nan)
    row["injury_known"] = known
    row.update({k: total[k] for k in ("eff_base", "pace_base", "poss_hat", "total_const")})
    return row


def build_refit(
    through: str,
    *,
    games: Sequence[GameBox] | None = None,
    injuries: Any = None,
    fit_source: Sequence[GameBox] | None = None,
    cache_dir: Path = CACHE_DIR,
    workers: int = 1,
) -> pd.DataFrame:
    """One row per game with ET date <= ``through`` (season 2018 on), columns ``COLUMNS``.

    ``games`` and ``injuries`` default to ``inputs.load_games`` / ``inputs.injury_reports``.
    Reports for dates before the holdout always come from the research index.
    A cold cache takes minutes per season; ``workers`` (at most 3) walks seasons in parallel and needs
    a ``__main__`` guard in the calling script.
    """
    if games is None or injuries is None:
        import inputs  # nba-pure-v1's shared loaders, so both halves see the same games

        games = inputs.load_games(through) if games is None else games
        injuries = inputs.injury_reports() if injuries is None else injuries
    games = sorted((g for g in games if g.date <= through), key=lambda g: (g.date, g.start_utc, g.event_id))
    if fit_source is None:
        fit_source = load_box_games(pf.BOX, end_date=pf.VAL_START)
    past_reports = pf._injuries()
    reports = _Reports(past_reports, injuries)

    seasons = sorted({g.season_year for g in games if g.season_year >= FIRST_TARGET})
    groups = [{s} for s in seasons if s < ARTIFACT_SEASON]
    late = {s for s in seasons if s >= ARTIFACT_SEASON}
    groups += [late] if late else []

    jobs = [(games, targets, reports, fit_source, cache_dir) for targets in groups]
    if workers > 1:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        with ProcessPoolExecutor(min(workers, 3)) as pool:
            done = list(pool.map(_season_rows, *zip(*jobs, strict=True)))
    else:
        done = [_season_rows(*job) for job in jobs]
    rows = [row for season_rows in done for row in season_rows]
    return pd.DataFrame(rows, columns=list(COLUMNS))


def _season_rows(
    games: Sequence[GameBox],
    targets: set[int],
    reports: _Reports,
    fit_source: Sequence[GameBox],
    cache_dir: Path,
) -> list[dict[str, Any]]:
    fits = fit_season(fit_source, min(targets), cache_dir)
    return _cached_walk(games, targets, fits, reports, fit_source, cache_dir)


def _cached_walk(
    games: Sequence[GameBox],
    targets: set[int],
    fits: Fits,
    reports: _Reports,
    fit_source: Sequence[GameBox],
    cache_dir: Path,
) -> list[dict[str, Any]]:
    """Seasons that ended before the holdout read only static files, so their rows are cached."""
    season = min(targets)
    if season >= ARTIFACT_SEASON:
        return walk_seasons(games, targets, fits, reports)
    seen = [g for g in games if g.season_year <= season]
    key = hashlib.sha256(
        (
            _fingerprint(seen)
            + _fingerprint(fit_games(fit_source, season))
            + _file_sha(pf.INJURIES)
            + _code_sha()
        ).encode()
    ).hexdigest()
    path = cache_dir / f"rows_{season}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["key"] == key:
            return cached["rows"]
    rows = walk_seasons(games, targets, fits, reports)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"key": key, "rows": rows}), encoding="utf-8")
    return rows


# ---------------------------------------------------------------- checks


def _artifact_inputs() -> dict[str, Any]:
    """Only the three fitted inputs and rating settings; its market-fitted fields are never read."""
    raw = json.loads(pf.ARTIFACT.read_text(encoding="utf-8"))
    return {k: raw[k] for k in ("rating_params", "box_prior", "minutes_model")}


def _old_rows() -> dict[str, dict[str, Any]]:
    """``player_fit.py walk``'s stored rows (artifact inputs). Scores are not used from here."""
    with pf.FEATURES.open(encoding="utf-8") as handle:
        return {row["event_id"]: row for row in map(json.loads, handle)}


def reproduction_report(cache_dir: Path = CACHE_DIR) -> dict[str, float]:
    """Largest absolute difference between the 2025-26 refit and the artifact's own outputs."""
    history = load_box_games(pf.BOX)
    fits = fit_season(history, ARTIFACT_SEASON, cache_dir)
    artifact = _artifact_inputs()
    assert artifact["rating_params"] == {
        "margin": {"half_life_days": MARGIN_H, "ridge": str(RIDGE)},
        "total": {"half_life_days": TOTAL_H, "ridge": str(RIDGE)},
    }
    want = MinutesModel.from_dict(artifact["minutes_model"])
    assert set(want.p_play) == set(fits.minutes.p_play)
    out = {
        "p_play": max(abs(want.p_play[k] - fits.minutes.p_play[k]) for k in want.p_play),
        "blowout": max(
            abs(want.blowout_starter - fits.minutes.blowout_starter),
            abs(want.blowout_bench - fits.minutes.blowout_bench),
        ),
    }
    diffs = []
    for h in (MARGIN_H, TOTAL_H):
        a, b = BoxPrior.from_dict(artifact["box_prior"][str(int(h))]), fits.priors[h]
        va = np.array([*a.gamma, *a.delta, a.hca, a.total_const, *a.fringe_rates])
        vb = np.array([*b.gamma, *b.delta, b.hca, b.total_const, *b.fringe_rates])
        diffs.append(float(np.max(np.abs(va - vb))))
    out["box_prior"] = max(diffs)

    old = _old_rows()
    new = walk_seasons(history, {ARTIFACT_SEASON}, fits, pf._injuries())
    worst = {"rows_exavail": 0.0, "rows_avail": 0.0, "rows_base": 0.0}
    for row in new:
        ref = old[row["event_id"]]
        for key in ("eff_base", "pace_base", "poss_hat", "total_const"):
            worst["rows_base"] = max(worst["rows_base"], abs(row[key] - ref[key]))
        for key in STRENGTHS:
            if ref["variants"]["exavail"]["reason"] is None:
                diff = abs(row[f"{key}_exavail"] - ref["variants"]["exavail"][key])
                worst["rows_exavail"] = max(worst["rows_exavail"], diff)
            if row["injury_known"]:
                worst["rows_avail"] = max(worst["rows_avail"], abs(row[key] - ref["variants"]["avail"][key]))
    known_old = sum(
        1 for r in new if old[r["event_id"]]["variants"].get("avail", {}).get("reason", 1) is None
    )
    out.update(worst)
    out["n_rows"] = len(new)
    out["n_injury_known_new"] = sum(r["injury_known"] for r in new)
    out["n_injury_known_old"] = known_old
    return out


def _day_bootstrap(diff: np.ndarray, days: Sequence[str], draws: int = 2000) -> tuple[float, float]:
    frame = pd.DataFrame({"d": diff, "day": days}).groupby("day")["d"].agg(["sum", "count"])
    sums, counts = frame["sum"].to_numpy(), frame["count"].to_numpy()
    pick = np.random.default_rng(20261221).integers(0, len(sums), (draws, len(sums)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def comparison_table(cache_dir: Path = CACHE_DIR, workers: int = 1) -> str:
    """Choose seasons only: the strengths' own margin and efficiency forecasts, old inputs vs refit.

    margin = hca + S_home - S_away; efficiency (points per 100 possessions, both teams) =
    total_const + 2 eff_base + U_home + U_away against the game's actual possessions.
    """
    end = f"{max(CHOOSE_SEASONS)}-07-31"  # nothing from the comparison window is loaded
    history = load_box_games(pf.BOX, end_date=end)
    refit = build_refit(end, games=history, injuries=pf._injuries(), cache_dir=cache_dir, workers=workers)
    new = {r["event_id"]: r for r in refit.to_dict("records")}
    old = _old_rows()
    artifact = _artifact_inputs()
    old_hca = artifact["box_prior"][str(int(MARGIN_H))]["hca"]
    lines = [
        (
            "| season | strengths | market | n | RMSE old | RMSE refit | MAE old | MAE refit | "
            "sq. error refit - old [95% CI] |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    collected: dict[tuple[str, str], list[tuple[str, str, float, float]]] = {}
    for season in CHOOSE_SEASONS:
        hca = fit_season(history, season, cache_dir).priors[MARGIN_H].hca
        games = [g for g in history if g.season_year == season and g.players and g.possessions()]
        for label, suffix in (("avail, else exavail", ""), ("exavail", "_exavail")):
            for g in games:
                n, o = new[g.event_id], old[g.event_id]
                variant = o["variants"]["exavail"]
                if not suffix and n["injury_known"]:
                    variant = o["variants"]["avail"]
                if variant.get("reason") is not None or math.isnan(n[f"S_home{suffix}"]):
                    continue
                actual_m = g.home_score - g.away_score
                actual_e = 100.0 * (g.home_score + g.away_score) / g.possessions()
                for market, actual, was, now in (
                    (
                        "margin",
                        actual_m,
                        old_hca + variant["S_home"] - variant["S_away"],
                        hca + n[f"S_home{suffix}"] - n[f"S_away{suffix}"],
                    ),
                    (
                        "efficiency",
                        actual_e,
                        o["total_const"] + 2 * o["eff_base"] + variant["U_home"] + variant["U_away"],
                        n["total_const"] + 2 * n["eff_base"] + n[f"U_home{suffix}"] + n[f"U_away{suffix}"],
                    ),
                ):
                    item = (str(season), g.date, actual - was, actual - now)
                    collected.setdefault((label, market), []).append(item)
    for (label, market), items in collected.items():
        for season in (*map(str, CHOOSE_SEASONS), "all"):
            part = [i for i in items if season in ("all", i[0])]
            was, now = np.array([i[2] for i in part]), np.array([i[3] for i in part])
            low, high = _day_bootstrap(now**2 - was**2, [i[1] for i in part])
            name = season if season == "all" else f"{int(season) - 1}-{season[2:]}"
            lines.append(
                f"| {name} | {label} | {market} | {len(part)} | {np.sqrt(np.mean(was**2)):.3f} | "
                f"{np.sqrt(np.mean(now**2)):.3f} | {np.mean(np.abs(was)):.3f} | {np.mean(np.abs(now)):.3f} | "
                f"{np.mean(now**2 - was**2):+.3f} [{low:+.3f}, {high:+.3f}] |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true", help="reproduce the artifact for 2025-26")
    parser.add_argument("--compare", action="store_true", help="choose seasons: old vs refit errors")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(reproduction_report(), indent=1))
    if args.compare:
        print(comparison_table(workers=3))


if __name__ == "__main__":
    main()
