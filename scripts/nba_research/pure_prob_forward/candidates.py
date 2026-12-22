"""History and pregame rows of v1, idea 2 and the combination for seasons after 2024-25.

Nothing here fits or chooses anything: form settings, player fits, idea 7's setting and the three shapes
are read from the freeze file as values, so a new season rolls over without a choice. See INTERFACE.md.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import pickle
import shutil
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    PlayerLayerState,
    RatingParams,
    by_date,
    game_features,
)
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form, slate
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.shape import MARGINS, TOTALS, ScoreDistribution, Shape
from scripts.nba_research.pure_prob_v2 import common, regulation
from scripts.nba_research.pure_prob_v2 import player_settings as ps

MODELS = ("v1", "idea2", "combined")
REGULATED = {"v1": False, "idea2": True, "combined": True}
THROUGH = regulation.THROUGH  # everything up to here is fitted on and digest-checked
LAST_PAST_SEASON = regulation.LAST_SEASON
VERSION = "nba-pure-forward-1"

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs" / "nba" / "pure_prob_forward"
FREEZE = OUT / "FROZEN.json"
MANIFEST_NAME = "FREEZE_MANIFEST.json"
WORK = inputs.RUNTIME / "research" / "nba_pure_forward"
CACHE = WORK / "cache"
HISTORY = WORK / "history"
BEFORE_TIP = timedelta(minutes=60)


class ForwardError(Exception):
    pass


class NotFrozen(ForwardError):
    pass


class FrozenMismatch(ForwardError):
    pass


class PastRowsChanged(ForwardError):
    pass


class NotReady(ForwardError):
    pass


class UnknownGame(ForwardError):
    pass


class CannotForecast(ForwardError):
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def guarded(*also: Path) -> Iterator[None]:
    """Writes only under this test's folders; v1's and v2's caches are used from copies."""
    sys.dont_write_bytecode = True
    theirs, pool = regulation.CACHE_DIR, shot_form.ProcessPoolExecutor
    with common.writes_only_under(CACHE, HISTORY, *also):
        mine = CACHE / "regulation_refit"
        if theirs.exists():
            shutil.copytree(theirs, mine, dirs_exist_ok=True)
        regulation.CACHE_DIR = mine
        # One thread: new box captures are parsed here, not in a process pool.
        shot_form.ProcessPoolExecutor = lambda *_a, **_k: ThreadPoolExecutor(max_workers=1)
        try:
            yield
        finally:
            regulation.CACHE_DIR, shot_form.ProcessPoolExecutor = theirs, pool


def _copy_whole(source: Path, target: Path, copier: Any) -> None:
    """A copy cut off part way never sits under the final name, where it would not be made again."""
    part = target.with_name(f"{target.name}.tmp")
    copier(source, part)
    part.replace(target)


@contextlib.contextmanager
def kept_caches() -> Iterator[None]:
    """Inside `guarded`: parsed captures stay parsed from one morning to the next.

    `guarded` throws v1's cache writes away and copies v1's shot cache over ours each time, so every capture
    newer than v1's own caches would be parsed again each morning, more of them every day.
    """
    theirs, shots = inputs.CACHE, shot_form.CACHE
    mine = CACHE / "inputs"
    mine.mkdir(parents=True, exist_ok=True)
    for path in theirs.glob("*"):
        # history-*.pkl is keyed by a digest of all its inputs, so an old copy is never read again.
        wanted = path.is_file() and not path.name.startswith("history-") and path.suffix != ".tmp"
        if wanted and not (mine / path.name).exists():
            _copy_whole(path, mine / path.name, shutil.copy2)
    own = CACHE / "shot_capture_cache.jsonl"
    if not own.exists() and shots.exists():
        _copy_whole(shots, own, shutil.copyfile)
    inputs.CACHE, shot_form.CACHE = mine, own
    try:
        yield
    finally:
        inputs.CACHE, shot_form.CACHE = theirs, shots


# ---- the freeze ------------------------------------------------------------------------------------------


def load_freeze(path: Path | str | None = None) -> dict[str, Any]:
    """The freeze file, after checking every file its manifest lists."""
    path = Path(path or FREEZE)
    manifest = path.with_name(MANIFEST_NAME)
    if not (path.is_file() and manifest.is_file()):
        raise NotFrozen(f"no freeze file and manifest at {path.parent}")
    listed = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    changed = [
        name
        for name, facts in listed.items()
        if not (REPO / name).is_file() or sha(REPO / name) != facts["sha256"]
    ]
    if changed:
        raise FrozenMismatch(f"changed since the freeze: {changed}")
    name = path.resolve()
    if (name.relative_to(REPO).as_posix() if name.is_relative_to(REPO) else name.as_posix()) not in listed:
        raise FrozenMismatch(f"{path} is not listed in its manifest")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["version"] != VERSION:
        raise FrozenMismatch(f"{path} holds {frozen['version']!r}, not {VERSION}")
    return frozen


def fits_of(values: dict[str, Any]) -> player_refit.Fits:
    return player_refit.Fits(
        player_refit.MinutesModel.from_dict(values["minutes"]),
        {float(h): player_refit.BoxPrior.from_dict(p) for h, p in values["priors"].items()},
    )


def chosen_of(values: dict[str, Any]) -> dict[str, tuple[ps.Setting, Any]]:
    """Idea 7's held setting and box prior per market."""
    return {
        market: (ps.Setting(**saved["setting"]), player_refit.BoxPrior.from_dict(saved["prior"]))
        for market, saved in values["idea7"].items()
    }


# ---- sources ---------------------------------------------------------------------------------------------


@dataclass
class Sources:
    """The games the player ratings walk over, as scored and as the regulation models learn them."""

    games: list[Any]
    regulated: list[Any]
    lines: Any

    def of(self, model: str) -> list[Any]:
        return self.regulated if REGULATED[model] else self.games


def load_sources(through: str) -> Sources:
    games = inputs.load_games(through)
    lines = regulation.load_linescores(games)
    return Sources(games, regulation.regulate_all(games, lines), lines)


def later_strengths(model: str, games: Sequence[Any], frozen: dict[str, Any], reports: Any) -> pd.DataFrame:
    """Refit columns of every game after 2024-25, walked with the frozen fits. Unplayed games get rows."""
    games = sorted(games, key=lambda g: (g.date, g.start_utc, g.event_id))
    seasons = sorted({g.season_year for g in games if g.season_year > LAST_PAST_SEASON})
    values = frozen["fits"][model]
    fits = fits_of(values)
    source = player_refit._Reports(player_refit.pf._injuries(), reports)
    if model == "combined":
        chosen = chosen_of(values)
        rows = []
        for season in seasons:
            rows += ps.walk_season(games, season, fits.minutes, chosen, source)
    else:
        rows = player_refit.walk_seasons(games, set(seasons), fits, source) if seasons else []
    return pd.DataFrame(rows, columns=list(player_refit.COLUMNS))


def past_frames(
    combined_final: pd.DataFrame, regulated_games: Sequence[Any]
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """(final-score rows, the rows the filter learns) through 2024-25, by v1's and v2's own routes.

    The combination's rows are the ones the freeze stored: rebuilding them refits idea 7's box priors.
    """
    v1 = fit.load_rows(THROUGH)
    v1 = v1[v1["season"] <= LAST_PAST_SEASON].reset_index(drop=True)
    return {
        "v1": (v1, v1),
        "idea2": regulation.regulation_rows(v1),
        "combined": (combined_final, regulation.learning_frame(combined_final, regulated_games)),
    }


def stored_rows(freeze: Path, frozen: dict[str, Any]) -> pd.DataFrame:
    entry = frozen["idea7_past_rows"]
    path = freeze.with_name(entry["file"])
    if not path.is_file() or sha(path) != entry["sha256"]:
        raise FrozenMismatch(f"{path} is not the file the freeze wrote")
    return pd.read_pickle(path)


def form_table(model: str, games: Sequence[Any], frozen: dict[str, Any]) -> pd.DataFrame:
    """The pregame form of every game in `games`, under the frozen settings."""
    form = frozen["form"]
    if model != "combined":
        return shot_form.select_form(games, form["v1_tuning"])
    by_season = form["combined_settings"]  # season -> setting; the last one is held from then on
    last = max(by_season, key=int)
    made: dict[tuple[float, ...], pd.DataFrame] = {}
    parts = []
    for season in sorted({g.season for g in games}):
        values = tuple(by_season.get(str(season), by_season[last]))
        if values not in made:
            made[values] = shot_form.compute_form(games, shot_form.Settings(*values))
        parts.append(made[values][made[values]["season"] == season])
    return pd.concat(parts).sort_values(["date_et", "event_id"]).reset_index(drop=True)


def form_for(form: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    lookup = form.set_index(form["event_id"].astype(str), drop=False)
    return lookup.loc[frame["event_id"].astype(str)].reset_index(drop=True)


def past_digest(final: pd.DataFrame, learning: pd.DataFrame, form: pd.DataFrame) -> str:
    """For v1 (learning is final) this is v1's `rows_sha256`."""
    digest = fit.rows_digest(final, form_for(form, final))
    if learning is final:
        return digest
    return hashlib.sha256((digest + fit.rows_digest(learning, None)).encode()).hexdigest()


# ---- the filter ------------------------------------------------------------------------------------------


def learn(frozen: dict[str, Any], model: str, learning: pd.DataFrame, form: pd.DataFrame) -> md.PureModel:
    """v1's filter after every played row of `learning`.

    `PureModel.update` refuses level scores, which are ordinary among regulation scores, so this is its
    body without that check.
    """
    pure = md.PureModel(md.Spec.from_dict(frozen["spec"]), Shape.from_dict(frozen["shapes"][model]))
    done = learning["home_score"].notna() & learning["away_score"].notna()
    played = learning[done & (learning["season"] >= ce.FIRST_SEASON)].reset_index(drop=True)
    learned = md._Learned()
    pure._run(played, learned, form, learn=True)
    learned.through = str(played["date_et"].astype(str).max())
    pure._learned = learned
    return pure


def predict(pure: md.PureModel, row: pd.DataFrame, form: pd.DataFrame) -> tuple[Any, ...]:
    """(centres, width facts, distribution) of one row, leaving the ratings as they are."""
    if (row["date_et"].astype(str) <= pure.through).any():
        raise CannotForecast(f"the ratings already hold scores through {pure.through}")
    centres, d = pure._run(row, md._thaw(md._freeze(pure._learned)), form, learn=False)
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    distribution = pure._distribution(centres, d)
    if not (np.isfinite(centres.mean).all() and np.isfinite(centres.variance).all()):
        raise CannotForecast("the filter cannot use this row")
    return centres, facts, distribution


# ---- ratings on the morning of the slate -----------------------------------------------------------------
#
# Everything a tip needs from the games of earlier days is the same for the whole slate, so it is walked
# once. These repeat the loops of `inputs.build_slate`, `player_refit.walk_seasons` and
# `player_settings.walk_season`, solving on the same days, because the solver starts from its last answer.


def v1_ratings(games: Sequence[Any], date_et: str) -> dict[str, PlayerLayerState]:
    """`inputs.build_slate`'s two states as of `date_et`."""
    states = inputs._new_states()
    for day, day_games in by_date(games):
        for state in states.values():
            state.begin_day(day, solve=False)
            state.add_games(day_games)
    for state in states.values():
        state.begin_day(date_et, solve=True)
    return _slim(states)


def later_ratings(
    model: str, games: Sequence[Any], season: int, date_et: str, frozen: dict[str, Any]
) -> dict[str, PlayerLayerState]:
    """The states `later_strengths` reaches on `date_et`, for a slate of `season`."""
    values = frozen["fits"][model]
    fits = fits_of(values)
    games = sorted(games, key=lambda g: (g.date, g.start_utc, g.event_id))
    if model == "combined":
        targets = {season}
        chosen = chosen_of(values)
        (margin_set, margin_prior), (total_set, total_prior) = chosen["margin"], chosen["total"]
        margin = RatingParams(
            margin_set.half_life, (margin_set.ridge,), (math.inf,), prior_minutes=margin_set.prior_minutes
        )
        total = RatingParams(
            total_set.half_life, (math.inf,), (total_set.ridge,), prior_minutes=total_set.prior_minutes
        )
    else:
        targets = {g.season_year for g in games if g.season_year > LAST_PAST_SEASON} | {season}
        margin = RatingParams(player_refit.MARGIN_H, (player_refit.RIDGE,), (math.inf,))
        total = RatingParams(player_refit.TOTAL_H, (math.inf,), (player_refit.RIDGE,))
        margin_prior, total_prior = fits.priors[player_refit.MARGIN_H], fits.priors[player_refit.TOTAL_H]
    states = {
        "m": PlayerLayerState(margin, margin_prior, fits.minutes),
        "t": PlayerLayerState(total, total_prior, fits.minutes),
    }
    for day, day_games in by_date(games):
        live = any(g.season_year in targets for g in day_games)
        played = [g for g in day_games if not player_refit.unplayed(g)]
        for state in states.values():
            state.begin_day(day, solve=live)
            state.add_games(played)
    for state in states.values():
        state.begin_day(date_et, solve=True)
    return _slim(states)


def _slim(states: dict[str, PlayerLayerState]) -> dict[str, PlayerLayerState]:
    """Drop what only further days would need; the history must pickle."""
    for state in states.values():
        state.team_pace = dict(state.team_pace)  # its default factory is a lambda
        state._S = state._b = None
        state._warm = {}
    return states


def later_row(
    model: str,
    states: dict[str, PlayerLayerState],
    game: Any,
    frozen: dict[str, Any],
    reports: Any,
    past_reports: Any,
):
    """`later_strengths`'s row of one unplayed game."""
    has_table = fits_of(frozen["fits"][model]).has_report_table
    source = player_refit._Reports(past_reports, reports) if has_table else None  # None: none before 2021
    row = player_refit._row(
        game_features(states["m"], game, source), game_features(states["t"], game, source)
    )
    return pd.DataFrame([row], columns=list(player_refit.COLUMNS))


def shot_rows(known: Sequence[Any], games: Sequence[Any], season: int, date_et: str, neutral: dict) -> list:
    """`known` plus one unplayed shot row per game of `games`, in form order."""
    added = [
        shot_form.Game(
            str(g.event_id), date_et, season, str(g.home_id), str(g.away_id), neutral.get(g.event_id, False)
        )
        for g in games
    ]
    ids = {g.event_id for g in added}
    kept = [g for g in known if g.event_id not in ids]
    return sorted([*kept, *added], key=lambda g: (g.date_et, g.event_id))


# ---- history ---------------------------------------------------------------------------------------------


@dataclass
class History:
    as_of_date: str
    built_utc: str
    season: int
    schedule: list[dict[str, Any]]
    results_through: str
    freeze_sha256: str
    sha256: dict[str, str]
    flags: list[str]
    missing_boxes: dict[str, list[str]]
    _frozen: dict[str, Any] = field(repr=False, default_factory=dict)
    _sources: Sources | None = field(repr=False, default=None)
    _slate: list[Any] = field(repr=False, default_factory=list)
    _neutral: dict[str, bool] = field(repr=False, default_factory=dict)
    _shot_games: list[Any] = field(repr=False, default_factory=list)
    _models: dict[str, md.PureModel] = field(repr=False, default_factory=dict)
    _ratings: dict[str, Any] = field(repr=False, default_factory=dict)
    _forms: dict[str, pd.DataFrame] = field(repr=False, default_factory=dict)
    _last_tip: datetime | None = field(repr=False, default=None)
    _past_reports: Any = field(repr=False, default=None)  # only for slates the research index covers

    def game_ids(self) -> list[str]:
        return [g["event_id"] for g in self.schedule]


def season_of(date_et: str) -> int:
    day = date.fromisoformat(date_et)
    return day.year + (day.month >= 8)


def _schedule(date_et: str) -> tuple[list[Any], dict[str, bool]]:
    """v1's `build_slate` choice of game list: local sources for old dates, ESPN for recent ones."""
    recent = inputs._shift(datetime.now(inputs.EASTERN).date().isoformat(), -inputs.RECENT_DAYS)
    if date_et < recent:
        day = [g for g in inputs.load_games(date_et) if g.date == date_et and inputs._is_output(g)]
        if day:
            return day, dict(inputs.neutral_flags(day))
    games, neutral = inputs.espn_schedule(date_et)
    return list(games), dict(neutral)


def build_history(as_of_date: str, *, freeze: Path | str | None = None, rebuild: bool = False) -> History:
    """Everything known at the start of `as_of_date` (ET), for all three models."""
    frozen = load_freeze(freeze)
    freeze_sha = sha(Path(freeze or FREEZE))
    folder = HISTORY / f"{as_of_date}_{freeze_sha[:12]}"
    saved, stamp = folder / "history.pkl", folder / "history.sha256"
    if not rebuild and saved.is_file() and stamp.is_file():
        blob = saved.read_bytes()
        if hashlib.sha256(blob).hexdigest() != stamp.read_text(encoding="utf-8").strip():
            raise FrozenMismatch(f"{saved} does not match its hash")
        return pickle.loads(blob)
    with guarded(), kept_caches():
        stored = stored_rows(Path(freeze or FREEZE), frozen)
        history = _build(as_of_date, frozen, freeze_sha, stored)
        folder.mkdir(parents=True, exist_ok=True)
        blob = pickle.dumps(history)
        saved.write_bytes(blob)
        stamp.write_text(hashlib.sha256(blob).hexdigest() + "\n", encoding="utf-8")
    return history


def _build(as_of_date: str, frozen: dict[str, Any], freeze_sha: str, stored: pd.DataFrame) -> History:
    day_before = inputs._shift(as_of_date, -1)
    if day_before < THROUGH:
        raise ValueError(f"{as_of_date} is inside the fitted seasons")
    sources = load_sources(day_before)
    sources.games = [g for g in sources.games if g.date < as_of_date]
    sources.regulated = [g for g in sources.regulated if g.date < as_of_date]
    if sources.games and datetime.now(UTC) < max(map(inputs.tip_of, sources.games)) + inputs.FINISH_LAG:
        raise NotReady("the earlier days' games have not finished")
    schedule, neutral = _schedule(as_of_date)
    shot_games = shot_form.load_games()
    past = past_frames(stored, sources.regulated)
    reports = inputs.injury_reports()
    artifact = inputs.build_history(day_before)
    artifact = artifact[
        (artifact["season"] > LAST_PAST_SEASON) & (artifact["date_et"].astype(str) < as_of_date)
    ].reset_index(drop=True)
    digests: dict[str, str] = {}
    models: dict[str, md.PureModel] = {}
    known = [g for g in shot_games if g.date_et < as_of_date]
    for model in MODELS:
        final, learning = past[model]
        form = form_table(model, known, frozen)
        digests[f"past_rows_{model}"] = past_digest(final, learning, form)
        if digests[f"past_rows_{model}"] != frozen["past_rows_sha256"][model]:
            raise PastRowsChanged(f"{model}: the rows through {THROUGH} differ from the frozen ones")
        later = fit.swap_strengths(artifact, later_strengths(model, sources.of(model), frozen, reports))
        if REGULATED[model]:
            later = regulation.learning_frame(later, sources.regulated)
        history = pd.concat([learning, later], ignore_index=True)
        digests[f"history_rows_{model}"] = fit.rows_digest(history, None)
        models[model] = learn(frozen, model, history, form_for(form, history))
    season = season_of(as_of_date)
    seasons = {g.season_year for g in schedule}
    ratings: dict[str, Any] = {}
    forms: dict[str, pd.DataFrame] = {}
    if schedule:
        ratings["v1"] = v1_ratings(sources.games, as_of_date)
        for model in ("idea2", "combined"):
            ratings[model] = {
                s: later_ratings(model, sources.of(model), s, as_of_date, frozen) for s in seasons
            }
        shots = shot_rows(known, schedule, season, as_of_date, neutral)
        ids = {str(g.event_id) for g in schedule}
        for model in MODELS:
            # v1 and idea 2 read the same form settings.
            table = forms["v1"] if model == "idea2" else form_table(model, shots, frozen)
            forms[model] = table[table["event_id"].astype(str).isin(ids)].reset_index(drop=True)
    missing = slate.missing_boxes(as_of_date, sources.games)
    flags = []
    unlined = sum(
        1
        for g in sources.games
        if g.season_year > LAST_PAST_SEASON and not regulation.usable_lines(g, sources.lines.get(g.event_id))
    )
    if unlined:
        flags.append(f"linescore missing: {unlined} games")
    return History(
        as_of_date=as_of_date,
        built_utc=datetime.now(UTC).isoformat(),
        season=season,
        schedule=[
            {
                "event_id": str(g.event_id),
                "date_et": g.date,
                "tip_utc": inputs.tip_of(g).isoformat(),
                "home_id": str(g.home_id),
                "away_id": str(g.away_id),
                "home_team": g.home_name,
                "away_team": g.away_name,
                "neutral": bool(neutral.get(g.event_id, False)),
            }
            for g in sorted(schedule, key=lambda g: (g.start_utc, g.event_id))
        ],
        results_through=max(g.date for g in sources.games),
        freeze_sha256=freeze_sha,
        sha256=digests,
        flags=flags,
        missing_boxes=missing,
        _frozen=frozen,
        _sources=sources,
        _slate=[inputs._unplayed(g) for g in schedule],  # a past date's list carries its results
        _neutral=neutral,
        _shot_games=known,
        _models=models,
        _ratings=ratings,
        _forms=forms,
        _last_tip=max(map(inputs.tip_of, sources.games), default=None),
        _past_reports=player_refit.pf._injuries() if as_of_date < HOLDOUT_START else None,
    )


# ---- one game --------------------------------------------------------------------------------------------


@dataclass
class ModelForecast:
    margin_centre: float
    total_centre: float
    margin_var: float
    total_var: float
    facts: list[float]
    p_home: float
    margin_mean: float
    total_mean: float
    margin_sd: float
    total_sd: float
    joint: np.ndarray = field(repr=False)
    row: pd.DataFrame = field(repr=False)
    form: pd.DataFrame = field(repr=False)


@dataclass
class GameForecast:
    game_id: str
    date_et: str
    home_id: str
    away_id: str
    tip_utc: str
    as_of_utc: str
    made_utc: str
    report_published_utc: str | None
    report_fetched_utc: str | None
    flags: list[str]
    input_sha256: dict[str, str]
    models: dict[str, ModelForecast]

    def as_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if k != "models"}
        skip = ("joint", "row", "form")
        out["models"] = {
            name: {k: v for k, v in one.__dict__.items() if k not in skip}
            for name, one in self.models.items()
        }
        return copy.deepcopy(out)


def _morning_inputs(history: History, game: Any, as_of: datetime, reports: Any) -> tuple:
    """(v1's row, why, {model: row}, {model: form}) from the states and forms built in the morning."""
    frozen = history._frozen
    if history._last_tip is not None and as_of < history._last_tip + inputs.FINISH_LAG:
        raise ValueError(f"as_of {as_of.isoformat()} is before the earlier days' games had finished")
    unplayed = inputs._unplayed(game)
    row, reasons = inputs._row(
        history._ratings["v1"], unplayed, reports, history._neutral.get(game.event_id, False), scores=False
    )
    base = inputs._frame([row])[list(slate.ROW_COLUMNS)].copy()
    rows = {"v1": base}
    for model in ("idea2", "combined"):
        states = history._ratings[model][game.season_year]
        rows[model] = fit.swap_strengths(
            base, later_row(model, states, unplayed, frozen, reports, history._past_reports)
        )
    forms = {model: form_for(history._forms[model], rows[model]) for model in MODELS}
    return base, reasons, rows, forms


def _walked_inputs(history: History, game: Any, as_of: datetime, reports: Any) -> tuple:
    """The same, walking all games again for this one game. Slow; what `_morning_inputs` is checked against."""
    sources = history._sources
    assert sources is not None
    frozen, day = history._frozen, history.as_of_date
    base = slate.build_rows(
        day, as_of, games=sources.games, schedule=[game], neutral=history._neutral, reports=reports
    )
    unplayed = inputs._unplayed(game)
    shots = shot_rows(history._shot_games, [game], history.season, day, history._neutral)
    rows, forms = {}, {}
    for model in MODELS:
        row = base
        if model != "v1":  # v1's own live row carries the artifact's strengths already
            table = later_strengths(model, [*sources.of(model), unplayed], frozen, reports)
            row = fit.swap_strengths(base, table)
        rows[model] = row
        forms[model] = form_for(form_table(model, shots, frozen), row)
    return base, base.attrs.get("why", {}).get(game.event_id, {}), rows, forms


def forecast_game(
    game_id: str,
    history: History,
    report: Any = None,
    *,
    tip_utc: datetime | str | None = None,
    walked: bool = False,
) -> GameForecast:
    """All three models for one game, as it stood 60 minutes before its tip.

    `tip_utc` is the live tip when it has moved since the history was built; a tip moved to another ET date
    is refused, since the ratings and rest days are those of the old one. `walked` takes the slow route that
    walks every earlier game again, to check the fast one.
    """
    game = next((g for g in history._slate if str(g.event_id) == str(game_id)), None)
    if game is None:
        raise UnknownGame(f"{game_id} is not on {history.as_of_date}")
    day = history.as_of_date
    if tip_utc is None:
        tip = inputs.tip_of(game)
    else:
        tip = datetime.fromisoformat(str(tip_utc))
        if tip.tzinfo is None:
            raise ValueError(f"tip_utc {tip_utc!r} has no time zone")
        tip = tip.astimezone(UTC)
        moved_to = tip.astimezone(inputs.EASTERN).date().isoformat()
        if moved_to != day:
            raise CannotForecast(f"{game_id}: the tip moved to {moved_to}, this history is for {day}")
        game = replace(game, start_utc=tip.isoformat())
    as_of = tip - BEFORE_TIP
    with guarded(), kept_caches():
        reports = inputs._as_of(inputs.injury_reports() if report is None else report, as_of)
        route = _walked_inputs if walked else _morning_inputs
        base, why, rows, forms = route(history, game, as_of, reports)
        made: dict[str, ModelForecast] = {}
        hashes = {"freeze": history.freeze_sha256} | dict(history.sha256)
        for model in MODELS:
            row, form = rows[model], forms[model]
            try:
                centres, facts, dist = predict(history._models[model], row, form)
            except ValueError as error:
                raise CannotForecast(f"{model} {game_id}: {error}") from error
            margin_mean, margin_sd = dist.margin_moments()
            total_mean, total_sd = dist.total_moments()
            made[model] = ModelForecast(
                float(centres.mean[0, 0]),
                float(centres.mean[0, 1]),
                float(centres.variance[0, 0]),
                float(centres.variance[0, 1]),
                [float(v) for v in facts[0]],
                float(dist.p_home[0]),
                float(margin_mean[0]),
                float(total_mean[0]),
                float(margin_sd[0]),
                float(total_sd[0]),
                dist.table(0),
                row.reset_index(drop=True),
                form,
            )
            hashes[f"row_{model}"] = fit.rows_digest(row, None)
            hashes[f"form_{model}"] = fit.rows_digest(form, None)
    published = base["report_published_utc"].iloc[0]
    published = None if pd.isna(published) or published == "" else str(published)
    hashes["report"] = hashlib.sha256(f"{published}|{hashes['row_v1']}".encode()).hexdigest()
    # fetched_times is keyed by datetime, not by the text stored above.
    fetched = slate.fetched_times(day).get(pd.Timestamp(published).to_pydatetime()) if published else None
    flags = list(history.flags)
    if why.get("injury"):
        flags.append(f"no injury report: {why['injury']}")
    if why.get("strengths"):
        flags.append(f"no player strengths: {why['strengths']}")
    teams = (str(game.home_id), str(game.away_id))
    boxes = [e for t in teams for e in history.missing_boxes.get(t, [])]
    if boxes:
        flags.append(f"box score missing: {', '.join(boxes)}")
    stale = [g for t in teams for g in shot_form.stale_form(history._shot_games, t, day)]
    if stale:
        flags.append(f"form stale: {len(stale)} earlier games")
    return GameForecast(
        game_id=str(game.event_id),
        date_et=day,
        home_id=teams[0],
        away_id=teams[1],
        tip_utc=tip.isoformat(),
        as_of_utc=as_of.isoformat(),
        made_utc=datetime.now(UTC).isoformat(),
        report_published_utc=published,
        report_fetched_utc=None if fetched is None else str(fetched),
        flags=flags,
        input_sha256=hashes,
        models=made,
    )


def distribution_of(frozen: dict[str, Any], model: str, one: ModelForecast) -> ScoreDistribution:
    """The forecast's distribution rebuilt from its numbers, for v1's grading."""
    return ScoreDistribution(
        Shape.from_dict(frozen["shapes"][model]),
        np.array([one.margin_centre]),
        np.array([one.total_centre]),
        np.array([one.margin_var]),
        np.array([one.total_var]),
        np.array([one.facts]),
    )


# ---- the joint file --------------------------------------------------------------------------------------


def write_joint(path: Path | str, one: GameForecast) -> dict[str, str]:
    """All three joint distributions of a game. Never overwrites."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"{path} must end in .npz")
    joint = np.stack([one.models[m].joint for m in MODELS])
    _check_sums(joint)
    with path.open("xb") as handle:
        np.savez_compressed(
            handle,
            event_id=np.array([one.game_id], dtype=np.str_),
            model=np.array(MODELS, dtype=np.str_),
            margins=MARGINS,
            totals=TOTALS,
            joint=joint,
        )
    return {"file": sha(path), "joint": hashlib.sha256(joint.tobytes()).hexdigest()}


def load_joint(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    _check_sums(out["joint"])
    return out


def _check_sums(joint: np.ndarray) -> None:
    if not np.isclose(joint.sum(axis=(-2, -1)), 1.0, rtol=0, atol=1e-9).all():
        raise ValueError("a joint distribution does not sum to 1")


__all__ = [
    "MODELS",
    "CannotForecast",
    "ForwardError",
    "FrozenMismatch",
    "GameForecast",
    "History",
    "ModelForecast",
    "NotFrozen",
    "NotReady",
    "PastRowsChanged",
    "UnknownGame",
    "build_history",
    "forecast_game",
    "load_joint",
    "write_joint",
]
