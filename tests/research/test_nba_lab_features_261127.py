"""Feature-lab tests (quick-261127-3kr T2). Synthetic fixtures only; no real outcome is read."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

LAB = Path(__file__).resolve().parents[2] / "scripts" / "nba_research" / "lab_261127"


def _load(name: str):
    if str(LAB) not in sys.path:
        sys.path.insert(0, str(LAB))
    spec = importlib.util.spec_from_file_location(f"nba_lab_t2_{name}", LAB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


feat = _load("features")

# ------------------------------------------------------------------ synthetic league


def _team_row(eid, day, season, team, opp, side, pts):
    return {
        "event_id": eid,
        "et_date": day,
        "season_year": season,
        "season_type": "regular-season",
        "team_id": team,
        "opp_team_id": opp,
        "home_away": side,
        "box_source": "team_box",
        "has_pbp": True,
        "fga": 88.0,
        "fgm": 40.0,
        "fg3a": 33.0,
        "fg3m": 12.0,
        "fta": 22.0,
        "ftm": 17.0,
        "orb": 10.0,
        "drb": 33.0,
        "tov": 14.0,
        "stl": 7.0,
        "blk": 5.0,
        "pf": 20.0,
        "pts": float(pts),
        "rim_fga": 30.0,
        "rim_fgm": 19.0,
        "mid_fga": 25.0,
        "mid_fgm": 10.0,
        "three_fga": 33.0,
        "three_fgm": 12.0,
        "ng_pts": float(pts) - 5,
        "ng_poss": 95.0,
        "clutch_pts": 3.0,
        "officials": "Ref A|Ref B|Ref C",
        "possessions": 100.0,
    }


def _league(n_days: int = 30, seed: int = 0, tweak: dict | None = None):
    rng = np.random.default_rng(seed)
    teams = [str(i) for i in range(1, 31)]
    rows, cohort, scores = [], [], {}
    start = pd.Timestamp("2019-10-20")
    eid = 1000
    for d in range(n_days):
        day = (start + pd.Timedelta(days=d)).date().isoformat()
        order = rng.permutation(teams)
        for i in range(0, 8, 2):
            home, away = str(order[i]), str(order[i + 1])
            eid += 1
            hs, as_ = int(rng.integers(95, 125)), int(rng.integers(95, 125))
            if tweak and str(eid) in tweak:
                hs, as_ = tweak[str(eid)]
            rows.append(_team_row(str(eid), day, 2020, home, away, "home", hs))
            rows.append(_team_row(str(eid), day, 2020, away, home, "away", as_))
            scores[str(eid)] = (hs, as_)
            cohort.append(
                {
                    "event_id": str(eid),
                    "et_date": day,
                    "season_year": 2020,
                    "home_team_id": home,
                    "away_team_id": away,
                    "home": f"T{home}",
                    "away": f"T{away}",
                    "line_margin": 2.0,
                    "line_total": 220.0,
                    "event_start_utc": f"{day}T23:30Z",
                }
            )
    tg = pd.DataFrame(rows)
    pg = pd.DataFrame(
        [
            {
                "event_id": r["event_id"],
                "team_id": r["team_id"],
                "player_id": f"{r['team_id']}-{k}",
                "minutes": 48.0,
                "season_year": 2020,
                "et_date": r["et_date"],
                "starter": k < 5,
                "active": True,
                "did_not_play": False,
            }
            for r in rows
            for k in range(5)
        ]
    )
    served = pd.DataFrame({"event_id": [c["event_id"] for c in cohort], "v9_est_possessions": 100.0})
    inputs = {"cohort": pd.DataFrame(cohort), "team_games": tg, "player_games": pg, "served": served}
    return inputs, scores


def test_point_in_time_same_day_game_is_excluded():
    inputs, scores = _league(n_days=12, seed=3)
    lib = feat.build_library(inputs, scores)
    last_day = lib["et_date"].max()
    same_day = lib[lib["et_date"] == last_day]["event_id"].tolist()
    assert len(same_day) >= 2  # two games on one ET date
    first = same_day[0]
    tweaked_scores = dict(scores)
    tweaked_scores[first] = (160, 60)  # a planted blowout in the earlier same-day game
    inputs2 = {**inputs, "team_games": inputs["team_games"].copy()}
    mask = inputs2["team_games"]["event_id"] == first
    inputs2["team_games"].loc[mask & (inputs2["team_games"]["home_away"] == "home"), "pts"] = 160.0
    lib2 = feat.build_library(inputs2, tweaked_scores)
    a = lib[lib["et_date"] == last_day].drop(columns=["event_id"]).reset_index(drop=True)
    b = lib2[lib2["et_date"] == last_day].drop(columns=["event_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)  # same-day rows never see the earlier game
    earlier = lib[lib["et_date"] < last_day]
    pd.testing.assert_frame_equal(earlier, lib2[lib2["et_date"] < last_day])


def test_library_rows_carry_no_target_outcome():
    inputs, scores = _league(n_days=6)
    lib = feat.build_library(inputs, scores)
    banned = {"away_score", "home_score", "actual_margin", "actual_total", "result"}
    assert not banned & set(lib.columns)
    assert not feat.OUTCOME_COLUMNS & set(lib.columns)
    assert {"event_id", "season_year", "et_date"} <= set(lib.columns)


def test_ridge_recovers_planted_strengths():
    rng = np.random.default_rng(7)
    teams = feat.TEAMS
    off = rng.normal(0, 4, 30)
    dfn = rng.normal(0, 4, 30)
    eng = feat.eff_engine(lam=3, k=1e-9, retention=0.0, hl="flat")
    for _ in range(1500):
        h, a = rng.choice(30, 2, replace=False)
        for t, o, is_home in ((h, a, True), (a, h, False)):
            y = 110 + off[t] - dfn[o] + (2.0 if is_home else 0.0) + rng.normal(0, 6)
            idx, vals = feat.eff_obs(teams[t], teams[o], is_home)
            eng.add(idx, vals, y, [feat.TIDX[teams[t]], 30 + feat.TIDX[teams[o]]])
    theta = eng.solve({})
    from scipy.stats import spearmanr

    assert spearmanr(theta[:30], off).correlation > 0.95
    assert spearmanr(theta[30:60], dfn).correlation > 0.95


def test_three_point_eb_shrink_pulls_small_samples_harder():
    league = 0.36
    small = feat.eb_rate(25, 50, league, 750)  # 50.0% on 50 attempts
    big = feat.eb_rate(750, 1500, league, 750)  # 50.0% on 1,500 attempts
    assert abs(small - league) < abs(big - league)
    assert small > league and big > league


def test_garbage_time_filter_drops_blowout_keeps_close():
    segs = [
        {"period": 4, "seconds_left": 500, "score_diff": 30, "pts": 6},
        {"period": 4, "seconds_left": 500, "score_diff": 4, "pts": 5},
    ]
    kept = feat.garbage_filter_segments(segs)
    assert [s["score_diff"] for s in kept] == [4]


def test_injury_rows_only_at_or_before_tip_minus_60():
    tip = "2023-01-10T00:30:00Z"
    rows = [
        {"player_name": "Doe, John", "observed_at_utc": "2023-01-09T22:30:00Z", "status": "Questionable"},
        {"player_name": "Doe, John", "observed_at_utc": "2023-01-09T23:30:00Z", "status": "Out"},  # tip-60
        {"player_name": "Doe, John", "observed_at_utc": "2023-01-10T00:00:00Z", "status": "Available"},
        {"player_name": "Roe, Rick", "observed_at_utc": "2023-01-10T00:15:00Z", "status": "Out"},
    ]
    kept = feat.injury_rows_before_tip(rows, tip)
    assert [(r["player_name"], r["status"]) for r in kept] == [("Doe, John", "Out")]


def test_norm_name_handles_report_and_box_forms():
    assert feat.norm_name("Jackson Jr., Jaren") == feat.norm_name("Jaren Jackson Jr.")
    assert feat.norm_name("Lopez, Brook") == "brook lopez"


def test_assert_prior_frame_refuses_current_season():
    with pytest.raises(feat.lc.CurrentSeasonOutcomeError):
        feat.assert_prior_frame(pd.DataFrame({"season_year": [2026, 2027], "et_date": ["a", "b"]}), "x")
    with pytest.raises(feat.lc.CurrentSeasonOutcomeError):
        feat.assert_prior_frame(pd.DataFrame({"season_year": [2026], "et_date": ["2026-07-02"]}), "x")


# ------------------------------------------------------------------ evaluate.py (written after the pin)

ev = _load("evaluate")


def _mini_rule(spec):
    return {
        "split": {"validation_start": "2021-01-01", "holdout_start": "2022-01-01"},
        "estimators": {"ridge_alpha_grid": [1, 10], "hgb": {"max_depth": 2, "max_iter": 20}},
        "target_b": {"threshold_grid": [0.5, 1.0, 1.5, 2.0]},
        "candidates": [spec],
    }


def _mini_data(signal: float, seed: int = 0, n_days: int = 1400):
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2018-06-01")
    for d in range(n_days):
        day = (start + pd.Timedelta(days=d)).date().isoformat()
        for g in range(6):
            x = rng.normal()
            line = rng.normal(3, 5)
            rows.append(
                {
                    "event_id": f"{d}-{g}",
                    "et_date": day,
                    "season_year": int(day[:4]) + 1,
                    "x1": x,
                    "days_from_opener": 50,
                    "b0__home_b2b": 0.0,
                    "b0__away_b2b": 0.0,
                    "line_margin": line,
                    "line_total": 220.0,
                    "y_margin": round(line + signal * x + rng.normal(0, 12)),
                    "y_total": 221,
                }
            )
    return pd.DataFrame(rows)


def _mini_spec():
    return {
        "id": "b|spread|NX",
        "target": "b",
        "market": "spread",
        "family": "NX",
        "kind": "new",
        "options": {"group": {"cols": ["x1"]}},
        "primary": "mse",
        "subset": None,
        "seasons": None,
        "pit_unverified": False,
        "prior_reads_charged": [],
    }


_EMPTY = {
    "prod": pd.DataFrame(columns=["event_id", "v9_model_margin", "v91t_model_total", "lr5_p_home"]),
    "deep": pd.DataFrame(columns=["event_id", "v9_model_margin", "v91t_model_total", "lr5_p_home"]),
}


def test_planted_signal_passes_screen_and_holdout_noise_is_no_go():
    spec = _mini_spec()
    rule = _mini_rule(spec)
    data = _mini_data(signal=6.0)
    ev_ = ev.Evaluator(rule, _EMPTY, data, draws=300)
    res = ev_.run_candidate(spec)
    assert res["stat"]["lo95"] > 0
    assert ev.shortlist([res], rule) == [spec["id"]]
    hold = ev_.run_candidate(spec, "holdout", dict(res["chosen"]))
    assert hold["stat"]["lo_kh"] > 0
    assert ev.verdicts(rule, {spec["id"]: hold})["b|spread"]["verdict"] == "GO-PROVISIONAL"
    noise = ev.Evaluator(rule, _EMPTY, _mini_data(signal=0.0, seed=4), draws=300)
    res0 = noise.run_candidate(spec)
    hold0 = noise.run_candidate(spec, "holdout", dict(res0["chosen"]))
    assert ev.verdicts(rule, {spec["id"]: hold0})["b|spread"]["verdict"] == "NO-GO"


def test_shortlist_takes_at_most_three_per_target_market():
    specs = [{**_mini_spec(), "id": f"b|spread|N{i}"} for i in range(5)]
    specs.append({**_mini_spec(), "id": "a|cover|V10", "target": "a", "market": "cover"})
    specs += [{**_mini_spec(), "id": f"a|spread|N{i}", "target": "a"} for i in range(3)]
    rule = {"candidates": specs}
    results = [{"id": s["id"], "stat": {"lo95": 0.1, "point": i / 10}} for i, s in enumerate(specs)]
    short = ev.shortlist(results, rule)
    assert sum(1 for s in short if s.startswith("b|spread")) == 3
    assert sum(1 for s in short if s.startswith(("a|spread", "a|cover"))) == 3  # cover counts as spread


def test_zscore_fitted_on_train_ignores_validation_and_holdout_rows():
    train = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0], "w": [0.0, 0.0, 0.0, 0.0]})
    z = ev.zscore_fit(train, ["x", "w"])
    snap = (z["mu"].copy(), z["sd"].copy(), list(z["ind"]))
    a = ev.zscore_apply(z, pd.DataFrame({"x": [10.0], "w": [1.0]}))
    b = ev.zscore_apply(z, pd.DataFrame({"x": [-50.0, 3.0], "w": [5.0, np.nan]}))
    assert z["mu"].equals(snap[0]) and z["sd"].equals(snap[1]) and z["ind"] == snap[2]
    np.testing.assert_allclose(
        ev.zscore_apply(z, train)[:, 0], (train["x"].fillna(7 / 3) - 7 / 3) / snap[1]["x"]
    )
    assert a.shape[1] == b.shape[1] == 3  # two columns + one train-missing indicator


def test_second_holdout_read_is_refused(tmp_path):
    log = tmp_path / "read_log.jsonl"
    ev.append_read_log(log, {"rule_sha256": "abc", "shortlist": []})
    with pytest.raises(ev.GuardError):
        ev.append_read_log(log, {"rule_sha256": "abc", "shortlist": ["x"]})
    assert len(log.read_text().splitlines()) == 1


def test_join_outcomes_refuses_current_season_before_scores():
    rows = [
        {"event_id": "1", "season_year": 2026, "event_start_utc": "2026-03-01T00:00Z"},
        {"event_id": "2", "season_year": 2027, "event_start_utc": "2026-11-21T00:30Z"},
    ]

    def scoreboard():
        raise AssertionError("scores were loaded before the guard refused")
        yield {}

    with pytest.raises(ev.lc.CurrentSeasonOutcomeError):
        ev.lc.join_outcomes(rows, scoreboard())


def test_guard_exits_2_on_hash_committed_copy_and_library_mismatch(tmp_path, monkeypatch):
    rule = {"id": "x", "library_sha256": "0" * 64}
    rp, sp = tmp_path / "rule.json", tmp_path / "rule.sha256"
    rp.write_text(json.dumps(rule))
    sp.write_text("f" * 64 + "  rule.json\n")
    with pytest.raises(ev.GuardError):
        ev.guard(rp, sp, tmp_path / "lib.parquet")  # hash differs
    # committed copy differs: a throwaway git repo
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    sp.write_text(ev.lc.canonical_sha256(rule) + "  rule.json\n")
    for args in (
        ["add", "rule.json", "rule.sha256"],
        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "pin"],
    ):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    assert ev.lc.verify_pin(rp, sp, repo=tmp_path)["rule_sha256"] == ev.lc.canonical_sha256(rule)
    rule2 = {**rule, "id": "edited"}
    rp.write_text(json.dumps(rule2))
    sp.write_text(ev.lc.canonical_sha256(rule2) + "  rule.json\n")
    with pytest.raises(ev.lc.PinError):
        ev.lc.verify_pin(rp, sp, repo=tmp_path)
    # library sha differs from the pinned rule (the real committed pin, a fake library file)
    fake_lib = tmp_path / "library.parquet"
    fake_lib.write_bytes(b"not the library")
    with pytest.raises(ev.GuardError):
        ev.guard(library_path=fake_lib)

    def refuse(*_a, **_k):
        raise ev.GuardError("planted")

    monkeypatch.setattr(ev, "guard", refuse)
    assert ev.main(["run", "--fabricate", "1", "--out", str(tmp_path / "o")]) == 2


def test_rendered_card_has_no_signed_three_digit_price_token():
    assert ev.PRICE_TOKEN.search("price -110 here") and ev.PRICE_TOKEN.search("+120")
    assert not ev.PRICE_TOKEN.search("2024-12-03 and -100.0% and 52.25 cents and n 10749")
    rule = {
        "id": "r",
        "k": {"screen_target_a": 1, "screen_target_b": 1},
        "groups": {
            "coverage": {"N1": {"decision": "restricted to seasons [2019]"}},
            "dropped_before_pin": {"N13": "x"},
        },
        "candidates": [{**_mini_spec(), "prior_reads_charged": ["G1"]}],
    }
    payload = {
        "rule_sha256": "a" * 64,
        "rule_commit": "b" * 40,
        "mode": "test",
        "outcome_join_audit": {
            "n_joined": 1,
            "min_et_date": "2020-01-01",
            "max_et_date": "2026-04-12",
            "seasons": [2020],
        },
        "verdicts": {"b|spread": {"verdict": "NO-GO", "passing": [], "shortlisted": []}},
        "holdout": {},
        "mde": {},
        "ablations_descriptive": {},
    }
    card = ev.render_card(rule, payload, [], {"verdict": "NO-LEAK", "max_share": 0.02})
    assert "NO-GO" in card and not ev.PRICE_TOKEN.search(card)
