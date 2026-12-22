"""As-of and season rollover checks of the candidates' row builders, on games through 2024-25 only.

2023-24 and 2024-25 stand in for "seasons after the fitted ones" by moving LAST_PAST_SEASON back.
"""

from __future__ import annotations

import json
from dataclasses import astuple, replace
from datetime import timedelta

import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import load_box_games
from scripts.nba_research.pure_prob_forward import candidates as cd
from scripts.nba_research.pure_prob_v1 import inputs, player_refit, shot_form, slate
from scripts.nba_research.pure_prob_v2 import player_settings as ps

ARTIFACT = cd.REPO / "config" / "models" / "research" / "nba-player-v10.json"
TARGET_DAY = "2024-11-15"


@pytest.fixture(scope="module")
def games():
    if not player_refit.pf.BOX.is_file():
        pytest.skip("box games are not on this machine")
    return load_box_games(player_refit.pf.BOX, end_date="2024-11-25")


@pytest.fixture(scope="module")
def frozen():
    artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    values = {"minutes": artifact["minutes_model"], "priors": artifact["box_prior"]}
    idea7 = {
        market: {"setting": setting._asdict(), "prior": artifact["box_prior"][str(int(setting.half_life))]}
        for market, setting in ps.OFF.items()
    }
    return {"fits": {"v1": values, "idea2": values, "combined": values | {"idea7": idea7}}}


def altered(game):
    """The same game with another score and box score."""
    players = game.players
    if players is not None:
        players = tuple(
            replace(p, minutes=p.minutes * 0.5, stats=tuple(v * 2 + 1 for v in p.stats)) for p in players
        )
    return replace(game, home_score=game.home_score + 17, players=players)


@pytest.fixture(scope="module")
def changed(games):
    return [altered(g) if g.date >= TARGET_DAY else g for g in games]


def upto(table: pd.DataFrame, games, last: str) -> pd.DataFrame:
    ids = {str(g.event_id) for g in games if g.date <= last}
    return table[table["event_id"].astype(str).isin(ids)].reset_index(drop=True)


@pytest.mark.parametrize("model", ["idea2", "combined"])
def test_later_strengths_ignore_that_games_and_later_box_scores(model, games, changed, frozen, monkeypatch):
    monkeypatch.setattr(cd, "LAST_PAST_SEASON", 2024)
    before = cd.later_strengths(model, games, frozen, [])
    after = cd.later_strengths(model, changed, frozen, [])
    kept_before, kept_after = upto(before, games, TARGET_DAY), upto(after, games, TARGET_DAY)
    wanted = {str(g.event_id) for g in games if g.season_year == 2025 and g.date <= TARGET_DAY}
    assert wanted and set(kept_before["event_id"].astype(str)) == wanted
    pd.testing.assert_frame_equal(kept_before, kept_after, check_exact=True)
    assert not before.equals(after), "the alteration never reaches a later game, so the test proves nothing"


def test_live_row_ignores_that_games_and_later_box_scores(games, changed):
    def row(source):
        game = next(g for g in source if g.date == TARGET_DAY)
        as_of = inputs.tip_of(game) - timedelta(minutes=60)
        return slate.build_rows(
            TARGET_DAY, as_of, games=source, schedule=[game], neutral={}, reports=inputs.Reports([])
        )

    pd.testing.assert_frame_equal(row(games), row(changed), check_exact=True)


def test_season_rollover_walks_both_seasons_without_choosing_anything(frozen, monkeypatch):
    if not player_refit.pf.BOX.is_file():
        pytest.skip("box games are not on this machine")
    every = load_box_games(player_refit.pf.BOX, end_date="2025-06-30")
    games = [g for g in every if g.date <= "2023-11-10" or "2024-07-01" <= g.date <= "2024-11-10"]
    monkeypatch.setattr(cd, "LAST_PAST_SEASON", 2023)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a setting or fit was chosen")

    for module, name in (
        (ps, "choose_season"),
        (ps, "score_grid"),
        (ps, "pick"),
        (player_refit, "fit_season"),
        (shot_form, "chosen"),
    ):
        monkeypatch.setattr(module, name, refuse)
    wanted = {str(g.event_id) for g in games if g.season_year > 2023}
    for model in cd.MODELS:
        table = cd.later_strengths(model, games, frozen, [])
        assert set(table["event_id"].astype(str)) == wanted


def test_the_last_combined_form_setting_is_held_into_a_new_season():
    games = [g for g in shot_form.load_games() if g.season == 2025 and g.date_et <= "2024-11-10"]
    if not games:
        pytest.skip("shot games are not on this machine")
    held = list(astuple(shot_form.chosen(shot_form.load_tuning(games), "adj", 2025)))
    earlier = cd.form_table("combined", games, {"form": {"combined_settings": {"2024": held}}})
    named = cd.form_table("combined", games, {"form": {"combined_settings": {"2025": held}}})
    pd.testing.assert_frame_equal(earlier, named, check_exact=True)
    assert cd.season_of("2026-10-20") == 2027
    assert cd.season_of("2027-06-10") == 2027
