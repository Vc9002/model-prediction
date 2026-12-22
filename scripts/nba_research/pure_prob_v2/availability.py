"""nba-pure-v1 next-version idea 1: better play probability and minutes.

Only two numbers in v1's team projection change: a candidate's P(play) and expected minutes. Ratings, box
prior, ridge sums, blowout slopes, the v1 play table and every filter setting stay v1's. Grid, choice and
extra bar: outputs/nba/pure_prob_v2/RULES_V2_AVAILABILITY.md.

A season's model is fitted on games of earlier seasons only. Reports are the latest at tip minus 60
minutes, and who played is read from earlier days only. v1 is imported and never edited; the season fits
are cached under ``nba_pure_v2`` and no rows are cached.

  python -m scripts.nba_research.pure_prob_v2.availability --run   # the one run, after v1 is locked
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from model_prediction.features.nba_player_ratings import (
    MIN_CANDIDATES,
    NO_CALL_INJURY_NAME_AMBIGUOUS,
    NO_CALL_ROSTER_THIN,
    SCALE_CAP,
    TEAM_MINUTES,
    GameBox,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    TeamProjection,
    TeamReport,
    by_date,
    decision_time,
    game_features,
    load_box_games,
    match_report,
)
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v2 import common

THROUGH = "2025-06-30"  # the last day of 2024-25; no later outcome is read
LAST_SEASON = 2025
CACHE_DIR = inputs.RUNTIME / "research" / "nba_pure_v2" / "availability_refit"
BRIER_PATH = common.OUT / "listed_brier_idea1.json"
STARTED_PATH = common.OUT / "started_idea1"  # written before the first fold with the idea on

RIDGES = (1.0, 10.0, 100.0)  # tried in this order after "off"; only a strictly better one replaces
RETURN_MISSED = (3, 5)
RETURN_SCORED = 3  # return minutes are scored on first games back after this many or more
MIN_PLAY_OBS = 2000
MIN_RETURN_OBS = 500
RETURN_PSEUDO = 20.0  # minutes added to both sides of the return ratio
RECORD_PSEUDO = 8.0  # listings' worth of the pooled Questionable rate in a player's own record
FIT_SHARE = 0.7  # the earliest part of the past a setting is fitted on; the rest scores it
CLIP = 0.005
GROUPS = ("listed", "unlisted", "unknown")


@dataclass(frozen=True)
class SeasonModel:
    """What one season changes. Every field's default is v1."""

    listed: tuple[float, ...] | None = None  # logistic weights; a fifth one uses the own record
    unlisted: tuple[float, ...] | None = None
    unknown: tuple[float, ...] | None = None
    return_missed: int | None = None
    return_factor: float = 1.0


OFF = SeasonModel()


def group_of(status: str) -> str | None:
    """Which weights a status uses. ``out`` keeps v1's value."""
    if status == "out":
        return None
    return status if status in ("unlisted", "unknown") else "listed"


def _logit(p: Any) -> Any:
    p = np.clip(p, CLIP, 1.0 - CLIP)
    return np.log(p / (1.0 - p))


def features(missed: np.ndarray, b2b: np.ndarray, record: np.ndarray) -> np.ndarray:
    gap = np.log1p(missed)
    return np.column_stack([np.ones(len(gap)), gap, b2b, gap * b2b, record])


def adjusted(base: np.ndarray, weights: Sequence[float], x: np.ndarray) -> np.ndarray:
    z = _logit(base) + x[:, : len(weights)] @ np.asarray(weights)
    return 1.0 / (1.0 + np.exp(-z))


class Record:
    """Each player's play rate when listed Questionable, from games of earlier days."""

    def __init__(self) -> None:
        self.players: dict[str, list[int]] = {}
        self.listed = self.played = 0

    def term(self, player_id: str) -> float:
        pooled = self.played / self.listed if self.listed else 0.5
        listed, played = self.players.get(player_id, (0, 0))
        own = (played + RECORD_PSEUDO * pooled) / (listed + RECORD_PSEUDO)
        return float(_logit(own) - _logit(pooled))

    def add(self, player_id: str, played: bool) -> None:
        counts = self.players.setdefault(player_id, [0, 0])
        counts[0] += 1
        counts[1] += played
        self.listed += 1
        self.played += played


def games_missed(state: PlayerLayerState, team_id: str, player_id: str, season_year: int) -> int:
    """This season's team games with a box score since the player last played for the team."""
    track = state.tracks[player_id]
    start = track.played_idx[-1] + 1 if track.played_idx else track.stint_start
    return sum(1 for e in state.team_log[team_id][start:] if e.has_box and e.season_year == season_year)


class AvailabilityState(PlayerLayerState):
    """v1's state with a season model applied to P(play) and minutes. With ``OFF`` it is v1."""

    model: SeasonModel = OFF
    record: Record

    def project_team(
        self,
        team_id: str,
        season_year: int,
        report: TeamReport | None = None,
        *,
        which_m: int = 0,
        which_t: int = 0,
    ) -> TeamProjection:
        """The base method with ``_expected`` in place of P(play) x mpg."""
        reason = self.team_status_reason(team_id, season_year)
        if reason is not None:
            return TeamProjection(reason)
        cands = self.candidates(team_id, season_year)
        if sum(1 for c in cands if c.mpg > 0) < MIN_CANDIDATES:
            return TeamProjection(NO_CALL_ROSTER_THIN)
        statuses: dict[str, str] = {}
        unmatched = 0
        if report is not None:
            if report.players is None:
                return TeamProjection(report.reason)
            matched, unmatched = match_report({c.player_id: c.name for c in cands}, report.players)
            if matched is None:
                return TeamProjection(NO_CALL_INJURY_NAME_AMBIGUOUS)
            statuses = matched
        default = "unknown" if report is None else "unlisted"
        b2b = self.rest_flags(team_id, self.today)[0]
        expected = {
            c.player_id: self._expected(team_id, season_year, c, statuses.get(c.player_id, default), b2b)
            for c in cands
        }
        total = sum(expected.values())
        replacement = 0.0
        if total > TEAM_MINUTES:
            factor = TEAM_MINUTES / total
        else:
            factor = min(SCALE_CAP, TEAM_MINUTES / total) if total > 0 else 0.0
            replacement = TEAM_MINUTES - factor * total
        minutes = {pid: e * factor for pid, e in expected.items()}
        strength = sum(m / 48.0 * self.rating(pid, "m", which_m) for pid, m in minutes.items())
        impact = sum(m / 48.0 * self.rating(pid, "t", which_t) for pid, m in minutes.items())
        strength += replacement / 48.0 * self.replacement_rating("m")
        impact += replacement / 48.0 * self.replacement_rating("t")
        return TeamProjection(None, strength, impact, replacement, len(cands), unmatched, minutes)

    def _expected(self, team_id: str, season_year: int, c: Any, status: str, b2b: bool) -> float:
        assert self.minutes_model is not None
        p = self.minutes_model.play_probability(status, c.bucket)
        mpg = c.mpg
        group = group_of(status)
        weights = None if group is None else getattr(self.model, group)
        n = self.model.return_missed
        if weights is None and n is None:
            return p * mpg
        missed = games_missed(self, team_id, c.player_id, season_year)
        if weights is not None:
            record = self.record.term(c.player_id) if status == "questionable" else 0.0
            x = features(np.array([missed]), np.array([float(b2b)]), np.array([record]))
            p = float(adjusted(np.array([p]), weights, x)[0])
        if n is not None and missed >= n:
            mpg *= self.model.return_factor
        return p * mpg


# ---- one walk --------------------------------------------------------------------------------------------


def _team_statuses(
    state: PlayerLayerState, game: GameBox, home: bool, injuries: Any
) -> tuple[list[Any], dict[str, str] | None]:
    """A team's candidates with usual minutes, and their report statuses (None: no usable report)."""
    team = game.home_id if home else game.away_id
    if state.team_status_reason(team, game.season_year) is not None:
        return [], None
    cands = [c for c in state.candidates(team, game.season_year) if c.mpg > 0]
    if injuries is None or not injuries.covers(game.date):
        return cands, None
    name = game.home_name if home else game.away_name
    report = injuries.team_report(game.date, game.away_name, game.home_name, name, decision_time(game))
    if report.players is None:
        return cands, None
    matched, _ = match_report({c.player_id: c.name for c in cands}, report.players)
    if matched is None:
        return cands, None
    return cands, {c.player_id: matched.get(c.player_id, "unlisted") for c in cands}


def _questionable(state: PlayerLayerState, games: Sequence[GameBox], injuries: Any) -> list[tuple[str, bool]]:
    """(player, played) for the day's Questionable listings, for the record of later days."""
    out: list[tuple[str, bool]] = []
    for game in games:
        if not game.players:
            continue
        for home in (True, False):
            _, statuses = _team_statuses(state, game, home, injuries)
            played = {p.player_id for p in game.side(home) if p.played}
            out += [(pid, pid in played) for pid, s in (statuses or {}).items() if s == "questionable"]
    return out


def walk_rows(
    games: Sequence[GameBox],
    targets: set[int],
    fits: player_refit.Fits,
    injuries: Any,
    model: SeasonModel,
) -> list[dict[str, Any]]:
    """``player_refit.walk_seasons`` with ``model`` applied."""
    days = list(by_date(games))
    wanted = [day for day, day_games in days if any(g.season_year in targets for g in day_games)]
    if not wanted:
        return []
    margin_h, total_h, ridge = player_refit.MARGIN_H, player_refit.TOTAL_H, player_refit.RIDGE
    states = {
        "m": AvailabilityState(
            RatingParams(margin_h, (ridge,), (math.inf,)), fits.priors[margin_h], fits.minutes
        ),
        "t": AvailabilityState(
            RatingParams(total_h, (math.inf,), (ridge,)), fits.priors[total_h], fits.minutes
        ),
    }
    record = Record()
    for state in states.values():
        state.model, state.record = model, record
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
                out.append(player_refit._row(margin, total))
        played = [g for g in day_games if not player_refit.unplayed(g)]
        listings = _questionable(states["m"], played, injuries)
        for state in states.values():
            state.add_games(played)
        for player_id, did_play in listings:
            record.add(player_id, did_play)
    return out


# ---- observations ----------------------------------------------------------------------------------------


OBSERVED = (
    "date",
    "season",
    "status",
    "bucket",
    "played",
    "missed",
    "b2b",
    "record",
    "usual",
    "actual",
)


def collect(games: Sequence[GameBox], fits: player_refit.Fits, injuries: Any, start: str) -> pd.DataFrame:
    """One row per candidate and team game from ``start``: what was known before it, and what happened.

    ``status`` "unknown" rows are every candidate; the other rows are those on a covered report, so a
    candidate of a covered game appears once in each, as in ``player_fit.py fit-minutes``.
    """
    margin_h = player_refit.MARGIN_H
    state = PlayerLayerState(
        RatingParams(365.0), None, fits.minutes, fringe_rates=fits.priors[margin_h].fringe_rates
    )
    record = Record()
    rows: list[tuple[Any, ...]] = []
    for day, day_games in by_date(games):
        state.begin_day(day, solve=False)
        for game in day_games:
            if day < start or not game.players:
                continue
            for home in (True, False):
                cands, statuses = _team_statuses(state, game, home, injuries)
                if not cands:
                    continue
                team = game.home_id if home else game.away_id
                b2b = float(state.rest_flags(team, day)[0])
                margin = abs(game.home_score - game.away_score)
                minutes = {
                    p.player_id: p.minutes / fits.minutes.blowout_factor(p.starter, margin)
                    for p in game.side(home)
                    if p.played
                }
                for c in cands:
                    missed = games_missed(state, team, c.player_id, game.season_year)
                    seen = ["unknown"] if statuses is None else ["unknown", statuses[c.player_id]]
                    for status in seen:
                        term = record.term(c.player_id) if status == "questionable" else 0.0
                        rows.append(
                            (
                                day,
                                game.season_year,
                                status,
                                c.bucket,
                                c.player_id in minutes,
                                missed,
                                b2b,
                                term,
                                c.mpg,
                                minutes.get(c.player_id, math.nan),
                            )
                        )
        played = [g for g in day_games if not player_refit.unplayed(g)]
        listings = _questionable(state, played, injuries)
        state.add_games(played)
        for player_id, did_play in listings:
            record.add(player_id, did_play)
    return pd.DataFrame(rows, columns=list(OBSERVED))


# ---- fit and choice --------------------------------------------------------------------------------------


def base_rates(obs: pd.DataFrame, minutes: MinutesModel) -> np.ndarray:
    """v1's table value for each row."""
    keys = list(zip(obs["status"], obs["bucket"], strict=True))
    table = {key: minutes.play_probability(*key) for key in set(keys)}
    return np.array([table[key] for key in keys], dtype=float)


def fit_weights(x: np.ndarray, base: np.ndarray, played: np.ndarray, ridge: float) -> tuple[float, ...]:
    """Ridge logistic regression on top of the table's log odds (Newton)."""
    offset = _logit(base)
    w = np.zeros(x.shape[1])
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-(offset + x @ w)))
        gradient = x.T @ (played - p) - ridge * w
        hessian = (x * (p * (1.0 - p))[:, None]).T @ x + ridge * np.eye(len(w))
        step = np.linalg.solve(hessian, gradient)
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return tuple(float(v) for v in w)


def _split(dates: np.ndarray) -> np.ndarray:
    """True for the earliest ``FIT_SHARE`` of the rows, cut between two dates."""
    return dates < np.sort(dates)[int(FIT_SHARE * len(dates))]


def choose_play(obs: pd.DataFrame, minutes: MinutesModel, group: str) -> tuple[tuple[float, ...] | None, str]:
    """(weights or None for off, what was chosen) from past rows of one group."""
    rows = obs[obs["status"].map(group_of) == group]
    if len(rows) < MIN_PLAY_OBS:
        return None, "off"
    base = base_rates(rows, minutes)
    x = features(*(rows[c].to_numpy(dtype=float) for c in ("missed", "b2b", "record")))
    played = rows["played"].to_numpy(dtype=float)
    early = _split(rows["date"].to_numpy(dtype=str))
    late = ~early
    if not early.any():
        return None, "off"
    best = float(np.mean((base[late] - played[late]) ** 2))
    chosen: tuple[int, float] | None = None
    for width in (4, 5) if group == "listed" else (4,):
        for ridge in RIDGES:
            w = fit_weights(x[early, :width], base[early], played[early], ridge)
            score = float(np.mean((adjusted(base[late], w, x[late]) - played[late]) ** 2))
            if score < best:
                best, chosen = score, (width, ridge)
    if chosen is None:
        return None, "off"
    width, ridge = chosen
    label = f"ridge {ridge:g}" + (" with own record" if width == 5 else "")
    return fit_weights(x[:, :width], base, played, ridge), label


def _return_factor(returns: pd.DataFrame, n: int) -> float:
    rows = returns[returns["missed"] >= n]
    ratio = (rows["actual"].sum() + RETURN_PSEUDO) / (rows["usual"].sum() + RETURN_PSEUDO)
    return float(min(1.0, ratio))


def choose_return(obs: pd.DataFrame) -> tuple[int | None, float]:
    """(N or None for off, factor) from past first games back."""
    # "unknown" rows hold every candidate exactly once.
    returns = obs[(obs["status"] == "unknown") & obs["played"] & (obs["missed"] >= RETURN_SCORED)]
    if len(returns) < MIN_RETURN_OBS:
        return None, 1.0
    early = _split(returns["date"].to_numpy(dtype=str))
    train, test = returns[early], returns[~early]
    if train.empty:
        return None, 1.0
    usual, actual = test["usual"].to_numpy(), test["actual"].to_numpy()
    best, chosen = float(np.mean((usual - actual) ** 2)), None
    for n in RETURN_MISSED:
        guess = np.where(test["missed"].to_numpy() >= n, usual * _return_factor(train, n), usual)
        score = float(np.mean((guess - actual) ** 2))
        if score < best:
            best, chosen = score, n
    return (None, 1.0) if chosen is None else (chosen, _return_factor(returns, chosen))


def choose(past: pd.DataFrame, minutes: MinutesModel) -> tuple[SeasonModel, dict[str, str]]:
    """The season model from earlier seasons' rows, and what the grid picked."""
    weights, labels = {}, {}
    for group in GROUPS:
        weights[group], labels[group] = choose_play(past, minutes, group)
    n, factor = choose_return(past)
    labels["return"] = "off" if n is None else f"N {n}"
    return SeasonModel(**weights, return_missed=n, return_factor=factor), labels


def listed_brier(obs: pd.DataFrame, minutes: MinutesModel, model: SeasonModel) -> dict[str, float]:
    """Play or no-play Brier on listed players (``out`` included), v1's table against ``model``."""
    rows = obs[~obs["status"].isin(("unknown", "unlisted"))]
    base = base_rates(rows, minutes)
    new = base.copy()
    if model.listed is not None:
        at = (rows["status"] != "out").to_numpy()
        x = features(*(rows[c].to_numpy(dtype=float) for c in ("missed", "b2b", "record")))
        new[at] = adjusted(base[at], model.listed, x[at])
    played = rows["played"].to_numpy(dtype=float)
    return {
        "n": len(rows),
        "v1": float(np.mean((base - played) ** 2)) if len(rows) else math.nan,
        "new": float(np.mean((new - played) ** 2)) if len(rows) else math.nan,
    }


# ---- rows ------------------------------------------------------------------------------------------------


@dataclass
class Refit:
    rows: pd.DataFrame  # player_refit.COLUMNS
    seasons: dict[str, dict[str, Any]]  # what each season's model is
    brier: dict[str, dict[str, float]]  # choose seasons


def build(
    games: Sequence[GameBox],
    source: Sequence[GameBox],
    injuries: Any,
    off: bool = False,
    guard: Callable[[], None] = common.guard,
) -> Refit:
    """Every season's rows, each with the model chosen from the seasons before it.

    ``games`` are walked for the rows; ``source`` (the box history) is what fits and observations read.
    Nothing after ``LAST_SEASON`` is used.
    """
    games = sorted(
        (g for g in games if g.season_year <= LAST_SEASON),
        key=lambda g: (g.date, g.start_utc, g.event_id),
    )
    source = [g for g in source if g.season_year <= LAST_SEASON]
    rows: list[dict[str, Any]] = []
    seasons: dict[str, dict[str, Any]] = {}
    brier: dict[str, dict[str, float]] = {}
    for season in sorted({g.season_year for g in games if g.season_year >= player_refit.FIRST_TARGET}):
        guard()
        fits = player_refit.fit_season(source, season, CACHE_DIR)
        model = OFF
        if not off:
            past = player_refit.fit_games(source, season)
            modelled = any(g.date >= player_refit.pf.MODEL_START for g in past)
            start = player_refit.pf.MODEL_START if modelled else player_refit.WARMUP_START
            seen = collect([g for g in source if g.season_year <= season], fits, injuries, start)
            model, labels = choose(seen[seen["season"] < season], fits.minutes)
            seasons[str(season)] = {"chosen": labels, "model": asdict(model)}
            if season in fit.CHOOSE_SEASONS:
                brier[str(season)] = listed_brier(seen[seen["season"] == season], fits.minutes, model)
        guard()
        rows += walk_rows(games, {season}, fits, injuries, model)
    return Refit(pd.DataFrame(rows, columns=list(player_refit.COLUMNS)), seasons, brier)


# ---- folds -----------------------------------------------------------------------------------------------


_PREPARED: dict[tuple[str, bool], tuple[pd.DataFrame, pd.DataFrame, Refit]] = {}


def _prepared(locked: common.Locked, off: bool) -> tuple[pd.DataFrame, pd.DataFrame, Refit]:
    """(rows with this idea's strengths, derived, refit), built once per process."""
    key = (locked.candidate, off)
    if key not in _PREPARED:
        common.guard()
        refit = build(
            inputs.load_games(THROUGH),
            load_box_games(player_refit.pf.BOX, end_date=THROUGH),
            player_refit._Reports(player_refit.pf._injuries(), inputs.injury_reports()),
            off,
        )
        kept = locked.frame[locked.frame["season"] <= LAST_SEASON].reset_index(drop=True)
        frame = fit.swap_strengths(kept, refit.rows)
        form = fit.load_form(fit.LAST_DATE, locked.columns)
        if form is not None:
            lookup = form.set_index(form["event_id"].astype(str))
            form = lookup.loc[frame["event_id"].astype(str)].reset_index(drop=True)
        common.guard()
        _PREPARED[key] = frame, common.derived(frame, form, locked.columns), refit
    return _PREPARED[key]


_claimed = False  # this process wrote the marker, so its later folds pass


def _refuse_if_spent() -> None:
    for path in (STARTED_PATH, BRIER_PATH):
        if path.exists():
            raise SystemExit(f"{path} exists: idea 1 has started its one run")


def _claim() -> None:
    """Spend the one run before anything with the idea on is computed: a crash must not allow a second."""
    global _claimed
    if _claimed:
        return
    _refuse_if_spent()
    STARTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with STARTED_PATH.open("x", encoding="utf-8") as handle:
            handle.write(f"{datetime.now(UTC).isoformat()}\n")
    except FileExistsError:
        raise SystemExit(f"{STARTED_PATH} exists: idea 1 has started its one run") from None
    _claimed = True


def fold(locked: common.Locked, target: int, off: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One target season with v1's tuned filter settings on this idea's strengths."""
    if not off:
        _claim()
    frame, d, refit = _prepared(locked, off)
    keep = frame["season"].to_numpy() <= target
    frame, d = frame[keep], d[keep]
    parts = {}
    for name in md.system_names(locked.candidate):
        common.guard()
        parts[name] = common.walk(name, locked.settings[target][name], frame, d, locked.columns)
    common.guard()
    done = fit._finish(common.fold_job(locked.candidate, target, parts, frame, d, locked.columns))
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    chosen = {
        "seasons": {s: v for s, v in refit.seasons.items() if int(s) <= target},
        "shape": done["shape"].to_dict(),
    }
    if not off:  # on disk before run_idea writes the rows, which spends the one run
        BRIER_PATH.parent.mkdir(parents=True, exist_ok=True)
        BRIER_PATH.write_text(json.dumps(refit.brier, indent=1), encoding="utf-8")
    return common.game_rows(frame, done, facts, target), chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true", required=True, help="idea 1's one run over the folds")
    parser.parse_args()
    _refuse_if_spent()
    common.guard()
    common.be_polite()
    # the fit caches and v1's copied caches go to CACHE_DIR; the marker, Brier file and rows to OUT
    with common.writes_only_under(CACHE_DIR, common.OUT):
        common.run_idea(1, fold)
    print(BRIER_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
