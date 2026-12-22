"""Idea 7's player rows for the combined run, from the settings idea 7 saved: no grid, no search.

Kept apart from `combined.py` and imported only when idea 7 is listed, so that 2 plus 8 runs without it.
With idea 2 on, the box priors and minutes models are fitted on regulation games.
"""

from __future__ import annotations

import contextlib
import functools
import io
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from model_prediction.features.nba_player_ratings import BoxPrior, RatingParams, load_box_games
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit
from scripts.nba_research.pure_prob_v2 import common, regulation
from scripts.nba_research.pure_prob_v2 import player_settings as ps


def box_priors(
    past: Sequence[Any], minutes_file: Path, folder: Path, prior_minutes: float
) -> dict[float, BoxPrior]:
    """v1's box fit on `past` at one prior minutes: idea 7's `score_grid` without its selection."""
    pf = player_refit.pf
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(minutes_file, folder / "minutes.json")
    with (
        player_refit._redirected(
            FITS=folder,
            HALF_LIVES=pf.HALF_LIVES,
            MODEL_START=pf.MODEL_START,
            load_box_games=lambda *_a, **_k: list(past),
            RatingParams=functools.partial(RatingParams, prior_minutes=prior_minutes),
        ),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        pf.cmd_fit_box()
    return {
        h: BoxPrior.from_dict(
            json.loads((folder / f"box_h{int(h)}.json").read_text(encoding="utf-8"))["prior"]
        )
        for h in pf.HALF_LIVES
    }


def settings_rows(
    games: Sequence[Any],
    source: Sequence[Any],
    reports: Any,
    settings: Mapping[str, Mapping[str, Mapping[str, Any]]],
    fits_dir: Path,
    work: Path,
) -> pd.DataFrame:
    """`player_settings.build` with each season's saved setting in place of its search."""
    rows: list[dict[str, Any]] = []
    seasons = sorted(
        {g.season_year for g in games if player_refit.FIRST_TARGET <= g.season_year <= regulation.LAST_SEASON}
    )
    for season in seasons:
        common.guard()
        fits = player_refit.fit_season(source, season, fits_dir)
        priors: dict[float, dict[float, BoxPrior]] = {}
        chosen = {}
        for market, saved in settings[str(season)].items():
            setting = ps.Setting(*(float(saved[k]) for k in ("half_life", "ridge", "prior_minutes")))
            if season < ps.FIRST_CHOSEN:
                if setting != ps.OFF[market]:
                    raise ValueError(f"season {season} has nothing to choose from but is not off")
                prior = fits.priors[setting.half_life]
            else:
                if setting.prior_minutes not in priors:
                    priors[setting.prior_minutes] = box_priors(
                        player_refit.fit_games(source, season),
                        fits_dir / f"fits_{season}" / "minutes.json",
                        work / f"season_{season}" / f"prior_{int(setting.prior_minutes)}",
                        setting.prior_minutes,
                    )
                prior = priors[setting.prior_minutes][setting.half_life]
            chosen[market] = (setting, prior)
        rows += ps.walk_season(games, season, fits.minutes, chosen, reports)
    return pd.DataFrame(rows, columns=list(player_refit.COLUMNS))


def build_players(
    frame: pd.DataFrame,
    regulated: bool,
    settings: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cache_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(final-score rows with idea 7's strengths, the same with the scores the filter learns from)."""
    games = inputs.load_games(regulation.THROUGH)
    source = load_box_games(player_refit.pf.BOX, end_date=regulation.THROUGH)
    if regulated:
        lines = regulation.load_linescores([*games, *source])
        games = regulation.regulate_all(games, lines)
        source = regulation.regulate_all(source, lines)
    rows = settings_rows(
        games,
        source,
        player_refit._Reports(player_refit.pf._injuries(), inputs.injury_reports()),
        settings,
        # Idea 2's fits are reused from this run's copy of them (a fit is redone only if its stamp differs);
        # without idea 2, v1's copied fits are read.
        regulation.refit_dir() if regulated else cache_dir / "v1_copies" / "player_refit",
        cache_dir / ("priors_regulation" if regulated else "priors"),
    )
    kept = frame[frame["season"] <= regulation.LAST_SEASON].reset_index(drop=True)
    final = fit.swap_strengths(kept, rows)
    return final, regulation.learning_frame(final, games) if regulated else final
