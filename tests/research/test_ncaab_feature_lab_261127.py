"""Synthetic-fixture tests for the NCAAB feature lab library (quick 261127-2zu Task 1). No real data is read."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[2] / "scripts" / "ncaab_research" / "feature_lab_261127"
sys.path.insert(0, str(LAB))
import lab_common as lc

_spec = importlib.util.spec_from_file_location("fl_build_library", LAB / "build_library.py")
bl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bl)


def _side(team: str, pts: float, conf: str = "c1") -> dict:
    return {
        "team": team,
        "name": f"T{team}",
        "conf": conf,
        "pts": float(pts),
        "fgm": 25.0,
        "fga": 60.0,
        "tpm": 7.0,
        "tpa": 20.0,
        "ftm": 12.0,
        "fta": 16.0,
        "reb": 35.0,
    }


def _event(eid: str, season: int, day: str, start: str, home: str, away: str, hp: float, ap: float) -> dict:
    return {
        "eid": eid,
        "season": season,
        "day": day,
        "start": start,
        "neutral": False,
        "conf_game": False,
        "home": _side(home, hp),
        "away": _side(away, ap),
    }


def _schedule(season: int = 2019, n_teams: int = 10, n_days: int = 12, seed: int = 3) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    k = 0
    for d in range(n_days):
        day = f"{season - 1}-12-{d + 1:02d}"
        teams = rng.permutation(n_teams)
        for j in range(0, n_teams, 2):
            h, a = str(teams[j]), str(teams[j + 1])
            out.append(_event(f"e{k}", season, day, f"{day}T20:00Z", h, a, 70 + rng.integers(-10, 10), 68))
            k += 1
    return out


def _rows_for(events: list[dict], target_eids: set[str]) -> list[dict]:
    S = bl.Season(events[0]["season"], events, {}, {}, {"use_totals": False, "orb_gap": 0.0, "tov_gap": 0.0})
    cohort = []
    for x in S.games:
        if x["eid"] in target_eids:
            cohort.append(
                {
                    "eid": x["eid"],
                    "day": x["day"],
                    "home": x["home"]["team"],
                    "away": x["away"]["team"],
                    "neutral": x["neutral"],
                    "conf_game": x["conf_game"],
                    "identity": {"event_id": x["eid"], "season": x["season"], "game_date": x["day"]},
                }
            )
    return bl.build_season_rows(
        S, cohort, None, None, {}, {}, {"polls": [], "players": {}, "roster_teams": set()}
    )


def test_point_in_time_excludes_same_day_earlier_game():
    ev = _schedule()
    day = ev[-1]["day"]
    team = ev[-1]["home"]["team"]
    # an EARLIER tip the same Eastern day for the same team must not enter the target game's history
    early = _event("early", 2019, day, f"{day}T12:00Z", team, "9", 99, 40)
    ev.append(early)
    rows = _rows_for(ev, {ev[-2]["eid"]})
    assert len(rows) == 1
    strictly_before = sum(1 for e in ev if e["day"] < day and team in (e["home"]["team"], e["away"]["team"]))
    assert rows[0]["n_home"] == strictly_before
    assert lc.history_end(["2019-01-01", "2019-01-02", "2019-01-02", "2019-01-03"], "2019-01-02") == 1


def test_point_in_time_features_ignore_target_and_same_day_scores():
    ev = _schedule()
    day = ev[-1]["day"]
    team = ev[-1]["home"]["team"]
    ev.append(_event("early", 2019, day, f"{day}T12:00Z", team, "9", 99, 40))
    target = ev[-2]["eid"]
    before = _rows_for(ev, {target})[0]
    for e in ev:
        if e["day"] == day:  # the target game's own score and every same-day score change
            e["home"]["pts"] += 37.0
            e["away"]["pts"] -= 11.0
            e["home"]["fgm"] += 5.0
    after = _rows_for(ev, {target})[0]
    assert before.keys() == after.keys()
    for k in before:
        a, b = before[k], after[k]
        if isinstance(a, float) and isinstance(b, float):
            assert a == pytest.approx(b, abs=1e-12), k
        else:
            assert a == b, k


def test_library_rows_carry_no_outcome_fields():
    ev = _schedule()
    rows = _rows_for(ev, {e["eid"] for e in ev if e["day"] == ev[-1]["day"]})
    df = pd.DataFrame(rows)
    lc.assert_outcome_free(df.columns)
    for bad in ("home_score", "margin", "total", "result"):
        with pytest.raises(ValueError):
            lc.assert_outcome_free([*df.columns, bad])


def test_ridge_recovers_planted_strengths():
    rng = np.random.default_rng(7)
    n, games = 40, 900
    o_true, d_true = rng.normal(0, 6, n), rng.normal(0, 6, n)
    h = rng.integers(0, n, games)
    a = (h + rng.integers(1, n, games)) % n
    off = np.concatenate([h, a])
    dfn = np.concatenate([a, h])
    vs = np.concatenate([np.full(games, 0.5), np.full(games, -0.5)])
    y = 100 + o_true[off] - d_true[dfn] + vs * 4 + rng.normal(0, 4, 2 * games)
    G, B = lc.side_normal_equations(off, dfn, vs, np.ones(2 * games), y[:, None], n)
    beta = lc.solve_side_ridge(G, B, n, 3.0, np.array([0.0]), np.array([100.0]))[:, 0]
    rank = lambda v: pd.Series(v).rank().to_numpy()
    assert np.corrcoef(rank(beta[:n]), rank(o_true))[0, 1] > 0.95
    assert np.corrcoef(rank(beta[n : 2 * n]), rank(d_true))[0, 1] > 0.95
    # margin ridge on the same schedule
    r_true = o_true + d_true
    marg = r_true[h] - r_true[a] + 3.0 + rng.normal(0, 5, games)
    des = lc.margin_design(h, a, np.ones(games), n)
    rb = lc.solve_margin_ridge(des, marg[:, None], np.ones(games), n, 3.0, 3.5)[:, 0]
    assert np.corrcoef(rank(rb[:n]), rank(r_true))[0, 1] > 0.95
    hub = lc.solve_margin_huber(des, marg, np.ones(games), n, 3.0, 3.5, 10.0)
    assert np.corrcoef(rank(hub[:n]), rank(r_true))[0, 1] > 0.95


def test_eb_shrink_pulls_small_samples_harder():
    league, m = 0.34, 250.0
    small = lc.eb_rate(5, 10, league, m)  # 50% on 10 attempts
    big = lc.eb_rate(150, 300, league, m)  # 50% on 300 attempts
    assert abs(small - league) < abs(big - league)
    assert league < small < big < 0.5


def test_possessions_formula():
    home = {"fga": 60, "orb": 10, "tov": 12, "fta": 20}
    away = {"fga": 55, "orb": 8, "tov": 14, "fta": 25}
    assert lc.team_possessions(60, 10, 12, 20) == pytest.approx(60 - 10 + 12 + 0.44 * 20)
    assert lc.game_possessions(home, away) == pytest.approx(0.5 * (70.8 + (55 - 8 + 14 + 11.0)))


def test_haversine_known_pair():
    # New York City to Los Angeles, great-circle about 3,936 km
    km = lc.haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
    assert km == pytest.approx(3936.0, rel=0.01)
    assert lc.tz_offset_hours(-74.0) - lc.tz_offset_hours(-118.2) == 3


def test_canonical_hash_stable_and_sensitive():
    rule = {"id": "x", "grid": [1, 2, 3], "nested": {"b": 1, "a": 2}}
    same = json.loads(json.dumps({"nested": {"a": 2, "b": 1}, "grid": [1, 2, 3], "id": "x"}))
    assert lc.canonical_sha256(rule) == lc.canonical_sha256(same)
    assert lc.canonical_json(rule) == '{"grid":[1,2,3],"id":"x","nested":{"a":2,"b":1}}'
    for edit in ({"id": "y"}, {"grid": [1, 2]}, {"nested": {"a": 2, "b": 2}}):
        assert lc.canonical_sha256(rule | edit) != lc.canonical_sha256(rule)


def test_split_falls_on_complete_dates():
    dates = [f"2024-01-{d:02d}" for d in range(1, 21) for _ in range(3)]
    vs, hs, n = lc.complete_date_split(dates)
    assert n == 20
    assert (vs, hs) == ("2024-01-13", "2024-01-17")
    cohorts = {}
    for d in dates:
        cohorts.setdefault(d, set()).add(lc.cohort_of(d, vs, hs))
    assert all(len(c) == 1 for c in cohorts.values())


def test_lock_filter():
    assert lc.is_locked(2027, None)
    assert lc.is_locked(None, "2026-11-14")
    assert lc.is_locked(2026, "2026-07-01")
    assert not lc.is_locked(2026, "2026-04-06")
    assert lc.et_day("2026-01-02T03:30Z") == "2026-01-01"  # 22:30 Eastern on Jan 1


def test_first_near_line_asks_uses_first_prestart_two_sided_side():
    base = {"market_type": "spread", "market_slug": "s1", "event_start_utc": "2026-11-20T00:00:00Z"}
    rows = [
        base
        | {
            "observed_at_utc": "2026-11-19T10:00:00Z",
            "long": {"bid": 0.49, "ask": 0.52},
            "short": {"bid": 0.48, "ask": 0.51},
        },
        base
        | {
            "observed_at_utc": "2026-11-19T08:00:00Z",
            "long": {"bid": 0.47, "ask": 0.50},
            "short": {"bid": 0.30, "ask": 0.40},
        },
        base | {"observed_at_utc": "2026-11-20T01:00:00Z", "long": {"bid": 0.1, "ask": 0.9}, "short": {}},
    ]
    out = lc.first_near_line_asks(rows)
    assert out == {"spread": [(0.50, 0.47)]}  # 08:00 is first; its short side is off-line


def _fake_manifest(cov: float = 0.99) -> dict:
    seasons = [str(s) for s in bl.COHORT_SEASONS]
    srcs = (
        "box",
        "player_box",
        "player_list_complete",
        "pit_player_features",
        "arena",
        "cbbd_roster",
        "cbbd_ap_poll",
    )
    return {
        "coverage": {s: {x: cov for x in seasons} for s in srcs},
        "rows_by_season": {s: 100 for s in seasons},
        "library_path": "data/x.parquet",
        "library_sha256": "0" * 64,
        "orb_tov_rule": {},
        "shooting_gate": {},
    }


def _fake_price() -> dict:
    mk = {
        m: {
            "taker_price_cents": 52.7,
            "ask_median_cents": 51.0,
            "ask_p75_cents": 53.0,
            "maker_reference_cents": 49.0,
            "n_sides": 10,
        }
        for m in ("spread", "total", "moneyline")
    }
    return {"source": "x", "selection": "y", "markets": mk}


def test_rule_k_counts_and_coverage_drop():
    rule = bl.build_rule(_fake_manifest(), _fake_price(), "2024-01-01", "2025-01-01", 900, {}, ["r"])
    bl.assert_k_counts(rule)
    # N13 and N15 retained (2 markets x 2 targets each), N14 dropped: 89 core + 8
    assert rule["multiplicity"]["screen_tests_total"] == 97
    assert "N14" in rule["dropped_before_pin"]
    low = _fake_manifest()
    for s in low["coverage"]["cbbd_ap_poll"]:
        low["coverage"]["cbbd_ap_poll"][s] = 0.5
    rule2 = bl.build_rule(low, _fake_price(), "2024-01-01", "2025-01-01", 900, {}, ["r"])
    bl.assert_k_counts(rule2)
    assert "N15" not in rule2["groups"] and rule2["multiplicity"]["screen_tests_total"] == 93
    assert lc.canonical_sha256(rule) != lc.canonical_sha256(rule2)


def test_player_box_gate_uses_totals_block():
    ev = {"e1": _event("e1", 2019, "2018-12-01", "2018-12-01T20:00Z", "1", "2", 70, 60)}
    side = {"fga": 60.0, "fta": 16.0, "fgm": 25.0, "fg3m": 7.0, "ftm": 12.0}

    def pb(team: str, pts: float, short: bool) -> dict:
        sums = dict(side) if not short else {**side, "fga": 55.0}  # one player missing from the list
        return {
            "team": team,
            "sums": sums,
            "tot_fga": 60.0,
            "tot_fta": 16.0,
            "tot_pts": pts,
            "complete": not short,
        }

    g = bl.shooting_gate(ev, {"e1": {"home": pb("1", 70.0, True), "away": pb("2", 60.0, False)}}, [2019])
    assert g["2019"]["gate_pass"] is True
    assert g["2019"]["totals_block_mismatch_share"] == 0.0
    assert g["2019"]["player_sums_mismatch_share"] == 1.0  # away sums give 69 points from the formula vs 60
    assert g["2019"]["complete_player_list_share"] == 0.5
