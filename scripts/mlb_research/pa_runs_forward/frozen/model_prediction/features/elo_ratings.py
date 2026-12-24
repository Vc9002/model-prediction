"""Elo ratings with configurable K-factor, home-field advantage, and margin scaling.

Computed chronologically from cached completed games only — zero look-ahead.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from math import log
from typing import Any

from .base import FeatureContext, GameRecord, register_feature

DEFAULT_ELO = 1500.0

# Shadow feature (quick 261129-mfu): the log-odds of the Elo win probability. Computed by one
# shared helper so research, walk-forward training rows and serving produce literally the same
# number; it stays inert until an artifact's feature_names lists it.
ELO_LOGIT_PROBABILITY_FEATURE = "elo_logit_probability"
_ELO_LOGIT_EPS = 1e-6


def elo_logit(probability: float) -> float:
    """Log-odds of ``probability`` with the 1e-6 clamp the research study used."""
    clamped = min(max(probability, _ELO_LOGIT_EPS), 1 - _ELO_LOGIT_EPS)
    return log(clamped / (1 - clamped))


def expected_win_probability(rating_a: float, rating_b: float, advantage: float = 0.0) -> float:
    """The one Elo logistic formula, shared by every Elo implementation in
    this project (team-sport, esports, KBO/NPB, tennis) so a future K-factor
    or sign correction only needs to happen once. ``advantage`` is added to
    ``rating_a`` before comparison -- home-field advantage for team sports,
    0.0 for a neutral-venue esports match. Each caller's own rating-update
    rule (margin-of-victory scaling, recency/tier weighting, offseason
    regression, tie handling) is genuinely sport-specific and stays local to
    that caller; only this core formula is shared.
    """
    return 1.0 / (1.0 + 10.0 ** (-(rating_a + advantage - rating_b) / 400.0))


# Per-sport tuning; falls back to the generic row.
ELO_CONFIG: dict[str, dict[str, float]] = {
    "mlb": {"k": 4.0, "home_advantage": 24.0, "offseason_regression": 0.00},
    "nba": {"k": 20.0, "home_advantage": 70.0, "offseason_regression": 0.35},
    "wnba": {"k": 20.0, "home_advantage": 60.0, "offseason_regression": 0.40},
    "nfl": {"k": 20.0, "home_advantage": 55.0, "offseason_regression": 0.50},
    "ncaaf": {"k": 25.0, "home_advantage": 75.0, "offseason_regression": 0.40},
    # Walk-forward grid search on data/historical/ncaab_games_all.jsonl (6,538 games,
    # 60/20/20 split): previously had no entry here, so it silently fell back to the
    # "generic" row below. holdout Brier 0.1946 (generic 50) vs 0.1936 (60, selected
    # on validation) -- see docs/handoffs/HANDOFF.md for the full calibration-bucket
    # finding (home teams win more than Elo predicts across nearly every bucket,
    # worst at p_home 0.4-0.5 where actual home win rate is ~60%; 60 does not fully
    # fix that, it is only the best single-constant value found).
    "ncaab": {"k": 20.0, "home_advantage": 60.0, "offseason_regression": 0.50},
    # Walk-forward grid search on Kaggle data (2026-11-05, same method/split as ncaab
    # above -- see docs/handoffs/HANDOFF.md): euroleague (babissamothrakis/
    # euroleague-datasets, 5,099 games) holdout Brier 0.2262 (generic 50) vs 0.2218
    # (100, selected on validation). acb and lnb (archangel0x01/
    # european-club-basketball-results-and-odds, "Spain ACB" / "France Pro A",
    # 5,984 / 5,429 games) holdout Brier 0.1999->0.1976 (acb, 80) and
    # 0.2097->0.2072 (lnb, 90). bbl ("Germany BBL", 6,089 games) was checked the
    # same way and generic 50 already won on holdout (proposed 40 made it worse,
    # 0.2130->0.2143) -- left on the generic row deliberately, not an oversight.
    # No dataset found yet for aba/nbl/wncaab; they stay on generic until one is.
    "euroleague": {"k": 20.0, "home_advantage": 100.0, "offseason_regression": 0.50},
    "acb": {"k": 20.0, "home_advantage": 80.0, "offseason_regression": 0.50},
    "lnb": {"k": 20.0, "home_advantage": 90.0, "offseason_regression": 0.50},
    "soccer": {"k": 20.0, "home_advantage": 60.0, "offseason_regression": 0.50},
    "tennis": {"k": 32.0, "home_advantage": 0.0, "offseason_regression": 0.50},
    "generic": {"k": 20.0, "home_advantage": 50.0, "offseason_regression": 0.50},
}


@dataclass
class EloBook:
    ratings: dict[str, float]
    k: float
    home_advantage: float
    qb_ratings: dict[str, float] = field(default_factory=dict)
    qb_starts: dict[str, int] = field(default_factory=dict)
    team_priors: dict[str, float] = field(default_factory=dict)
    default_prior: float = DEFAULT_ELO

    def rating(self, team: str) -> float:
        if team in self.ratings:
            return self.ratings[team]
        return self.team_priors.get(team, self.default_prior)

    def expected_home_win(self, home: str, away: str) -> float:
        return expected_win_probability(self.rating(home), self.rating(away), self.home_advantage)

    def expected_neutral_win(self, first_team: str, second_team: str) -> float:
        """Venue-neutral win probability from the same point-in-time ratings."""
        return expected_win_probability(self.rating(first_team), self.rating(second_team))

    def expected_qb_adjusted_win(
        self,
        home: str,
        away: str,
        home_qb: str | None = None,
        away_qb: str | None = None,
        is_neutral: bool = False,
        qb_weight: float = 0.20,
        backup_penalty: float = 45.0,
    ) -> float:
        """Calculate venue-aware and starter-aware win probability."""
        r_home = self.rating(home)
        r_away = self.rating(away)

        if home_qb:
            q_home = self.qb_ratings.get(home_qb, DEFAULT_ELO)
            starts_home = self.qb_starts.get(home_qb, 0)
            pen_home = -backup_penalty if (starts_home < 3 or q_home < (DEFAULT_ELO - 60.0)) else 0.0
            eff_home = r_home + qb_weight * (q_home - DEFAULT_ELO) + pen_home
        else:
            eff_home = r_home

        if away_qb:
            q_away = self.qb_ratings.get(away_qb, DEFAULT_ELO)
            starts_away = self.qb_starts.get(away_qb, 0)
            pen_away = -backup_penalty if (starts_away < 3 or q_away < (DEFAULT_ELO - 60.0)) else 0.0
            eff_away = r_away + qb_weight * (q_away - DEFAULT_ELO) + pen_away
        else:
            eff_away = r_away

        adv = 0.0 if is_neutral else self.home_advantage
        return expected_win_probability(eff_home, eff_away, adv)

    def update(self, game: GameRecord) -> None:
        expected = self.expected_home_win(game.home_team, game.away_team)
        outcome = (
            1.0 if game.home_score > game.away_score else 0.0 if game.home_score < game.away_score else 0.5
        )
        margin = abs(game.margin)
        # Margin-of-victory multiplier (538-style log scaling, autocorrelation damped).
        rating_gap = self.rating(game.home_team) + self.home_advantage - self.rating(game.away_team)
        winner_gap = rating_gap if outcome >= 0.5 else -rating_gap
        multiplier = log(max(margin, 1) + 1) * (2.2 / (winner_gap * 0.001 + 2.2))
        delta = self.k * multiplier * (outcome - expected)
        self.ratings[game.home_team] = self.rating(game.home_team) + delta
        self.ratings[game.away_team] = self.rating(game.away_team) - delta

        h_qb = getattr(game, "home_starter_name", None)
        a_qb = getattr(game, "away_starter_name", None)
        if h_qb and a_qb and h_qb != "Unknown" and a_qb != "Unknown":
            r_hqb = self.qb_ratings.get(h_qb, DEFAULT_ELO)
            r_aqb = self.qb_ratings.get(a_qb, DEFAULT_ELO)
            exp_qb = 1.0 / (1.0 + 10.0 ** (-(r_hqb - r_aqb) / 400.0))
            delta_qb = 16.0 * (multiplier * 0.7) * (outcome - exp_qb)
            self.qb_ratings[h_qb] = r_hqb + delta_qb
            self.qb_ratings[a_qb] = r_aqb - delta_qb
            self.qb_starts[h_qb] = self.qb_starts.get(h_qb, 0) + 1
            self.qb_starts[a_qb] = self.qb_starts.get(a_qb, 0) + 1


def build_elo(
    games: Iterable[GameRecord],
    sport: str,
    offseason_regression: float | None = None,
    offseason_gap_days: int = 90,
    home_advantage: float | None = None,
    team_priors: dict[str, float] | None = None,
    default_prior: float = DEFAULT_ELO,
    k: float | None = None,
) -> EloBook:
    """Build chronological Elo ratings with offseason regression.

    When more than ``offseason_gap_days`` pass between consecutive games for
    the same sport (or when a new season is detected), all team ratings are
    regressed ``offseason_regression`` fraction toward their baseline prior before the
    next game is processed.

    Args:
        games: game records sorted chronologically by start time
        sport: sport key for config lookup
        offseason_regression: fraction to pull toward baseline prior (0.0=none, 1.0=full reset)
        offseason_gap_days: consecutive-day gap that triggers regression
        home_advantage: optional explicit home advantage (overriding sport config default)
        team_priors: optional mapping from team names to their baseline initial Elo rating
        default_prior: fallback baseline rating for teams not in team_priors
        k: optional per-artifact K-factor; None keeps the sport's ``ELO_CONFIG`` K for every caller
    """
    config = ELO_CONFIG.get(sport.lower(), ELO_CONFIG["generic"])
    if offseason_regression is None:
        offseason_regression = float(config.get("offseason_regression", 0.5))
    adv = float(config["home_advantage"]) if home_advantage is None else float(home_advantage)
    book = EloBook(
        ratings={},
        k=float(config["k"]) if k is None else float(k),
        home_advantage=adv,
        team_priors=team_priors or {},
        default_prior=default_prior,
    )
    sorted_games = sorted(games, key=lambda item: item.start)
    if not sorted_games:
        return book

    last_game_date: datetime | None = None
    for game in sorted_games:
        game_date = _parse_game_date(game)
        if game_date is not None and last_game_date is not None:
            gap = (game_date - last_game_date).days
            if gap > offseason_gap_days:
                _apply_offseason_regression(book, offseason_regression)

        book.update(game)

        if game_date is not None:
            last_game_date = game_date

    return book


def _parse_game_date(game: GameRecord) -> datetime | None:
    """Parse a game's start time as a date for gap detection."""
    try:
        ts = str(game.start).replace("Z", "+00:00")
        return datetime.fromisoformat(ts)
    except (ValueError, TypeError):
        return None


def _apply_offseason_regression(book: EloBook, regression: float) -> None:
    """Regress all team and QB ratings toward their prior baseline by the given fraction."""
    if regression <= 0 or not book.ratings:
        return
    factor = 1.0 - regression
    for team in list(book.ratings.keys()):
        target = book.team_priors.get(team, book.default_prior)
        book.ratings[team] = target * regression + book.ratings[team] * factor
    for qb in list(book.qb_ratings.keys()):
        book.qb_ratings[qb] = DEFAULT_ELO * regression + book.qb_ratings[qb] * factor


@register_feature("ratings")
def elo_snapshot(context: FeatureContext) -> dict[str, Any]:
    book = build_elo(context.games, context.sport)
    return {
        "k": book.k,
        "home_advantage": book.home_advantage,
        "ratings": {team: round(rating, 2) for team, rating in sorted(book.ratings.items())},
    }
