"""Pure functions of the NCAAF-7 / NCAAF-8 study (scripts/ncaaf_research/total_261204/lib.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "total_261204" / "lib.py"
_SPEC = importlib.util.spec_from_file_location("ncaaf_total_261204_lib", _PATH)
lib = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = lib
_SPEC.loader.exec_module(lib)


def _qb(event, kickoff, qb, att=30.0, yds=240.0, team="1", season=2020):
    return {
        "event_id": event,
        "kickoff_utc": kickoff,
        "season": season,
        "team_id": team,
        "qb_id": qb,
        "qb_att": att,
        "qb_yds": yds,
    }


def _season():
    return [
        _qb("a", "2020-09-05T16:00Z", "starter"),
        _qb("b", "2020-09-12T16:00Z", "starter"),
        _qb("c", "2020-09-19T16:00Z", "backup", yds=100.0),
        _qb("d", "2020-09-26T16:00Z", "starter"),
    ]


def test_cutoff_is_the_instant_and_the_season():
    assert lib.is_allowed(2025, "2026-01-20T00:30:00+00:00")
    assert not lib.is_allowed(2026, "2026-07-01T00:00:00Z")
    assert not lib.is_allowed(2025, "2026-08-01T00:00:00Z")


def test_v7_columns_use_both_sides_plays():
    row = {"home_e": {"ppd": 2.0, "plays": 70.0}, "away_e": {"ppd": 1.0, "plays": 60.0}}
    assert lib.v7_columns([row]).tolist() == [[260.0, 130.0, 390.0]]


def test_ridge_matches_least_squares_when_unpenalised_and_handles_no_columns():
    x = np.arange(20.0)[:, None]
    y = 3.0 + 2.0 * x[:, 0]
    assert np.allclose(lib.fit_ridge(x, y, alpha=0.0).predict(x), y)
    assert np.allclose(lib.fit_ridge(np.zeros((20, 0)), y).predict(np.zeros((2, 0))), y.mean())


def test_shift_moves_the_over_probability_with_the_total():
    up = lib.shift_prob(np.array([0.5]), np.array([1.0]), np.array([10.0]))
    assert 0.53 < up[0] < 0.55
    assert np.isclose(lib.shift_prob(np.array([0.3]), np.array([0.0]), np.array([10.0]))[0], 0.3)


def test_cluster_bootstrap_point_is_the_row_mean():
    values = np.array([1.0, 1.0, 1.0, 5.0])
    point, lo, hi = lib.cluster_boot(values, ["w1", "w1", "w1", "w2"], lambda m: m[:, 0], n_boot=500)
    assert point == 2.0
    assert lo == 1.0 and hi == 5.0


def test_qb_flags_follow_the_actual_starter():
    f = lib.qb_features(_season())
    assert f[("a", "1")]["never_seen"] == 1.0 and f[("a", "1")]["backup"] == 0.0
    assert f[("c", "1")]["backup"] == 1.0 and f[("c", "1")]["changed"] == 1.0
    assert f[("c", "1")]["d_ref"] < 0.0
    assert f[("d", "1")]["backup"] == 0.0 and f[("d", "1")]["changed"] == 1.0


def test_target_game_statistics_never_reach_the_features():
    base = lib.qb_features(_season())
    changed = _season()
    changed[2] = _qb("c", "2020-09-19T16:00Z", "backup", att=5.0, yds=400.0)
    after = lib.qb_features(changed)
    for key in (*lib.QB_FEATURES, lib.QB_HINDSIGHT):
        assert after[("c", "1")][key] == base[("c", "1")][key]


def test_only_the_hindsight_column_sees_later_games():
    base = lib.qb_features(_season())
    later = [*_season(), _qb("e", "2020-10-03T16:00Z", "backup", yds=400.0)]
    after = lib.qb_features(later)
    for key in lib.QB_FEATURES:
        assert after[("c", "1")][key] == base[("c", "1")][key]
    assert after[("c", "1")][lib.QB_HINDSIGHT] > base[("c", "1")][lib.QB_HINDSIGHT]


def test_starter_override_changes_only_that_games_identity():
    rows = _season()
    rows[2] = {**rows[2], "starter_id": "starter"}
    f = lib.qb_features(rows)
    assert f[("c", "1")]["backup"] == 0.0
    assert f[("d", "1")]["changed"] == 1.0  # history still holds the top passer of game c


def test_first_passer_is_the_first_matching_dropback_not_the_busiest():
    def play(kind, text, team="1"):
        return {"type": {"text": kind}, "text": text, "start": {"team": {"id": team}}}

    athletes = [{"athlete": {"id": i, "displayName": n}} for i, n in (("7", "Al Able"), ("8", "Bo Baker"))]
    body = {
        "boxscore": {
            "players": [{"team": {"id": "1"}, "statistics": [{"name": "passing", "athletes": athletes}]}]
        },
        "drives": {
            "previous": [
                {"plays": [play("Rush", "Bo Baker run for 3 yds"), play("Pass Reception", "TEAM pass")]},
                {"plays": [play("Sack", "(Shotgun) Al Able sacked for a loss of 2 yards")]},
                {"plays": [play("Pass Incompletion", "Bo Baker pass incomplete")]},
            ]
        },
    }
    assert lib.first_passers(body) == {"1": "7"}


def test_offseason_change_is_flagged_once():
    rows = [*_season(), _qb("n", "2021-09-04T16:00Z", "newman", season=2021)]
    f = lib.qb_features(rows)[("n", "1")]
    assert f["offseason_new"] == 1.0 and f["backup"] == 0.0 and f["changed"] == 0.0
