"""quick-261127-3kq Task 2: feature lab (synthetic fixtures only; no env vars, no real outcomes)."""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
LAB = REPO / "scripts" / "ncaaf_research" / "feature_lab_261127"
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "baseline_261127"))
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import build_library as bl
import evaluate as ev
import ncaaf_common_261127 as nc
import pbp_extra as px


# ------------------------------------------------------------------------------------------------ fixtures
def _ctx(**kw) -> bl.Context:
    base = {
        "venues": {},
        "team_home": {},
        "sp": {},
        "polls": {},
        "tenure": {},
        "prev_rating": {},
        "fbs_teams": frozenset(),
        "fcs_conf_tier": {},
        "next_opp": {},
        "walk_mu": {},
        "v71_side": {},
    }
    base.update(kw)
    return bl.Context(**base)


def _extra(eid: str, team: str, opp: str, kick: datetime, pts: float) -> dict:
    row = {
        "event_id": eid,
        "team_id": team,
        "opponent_id": opp,
        "points_for": pts,
        "epa_sum_ng": pts / 10,
        "epa_n_ng": 60,
        "epa_sum": pts / 10,
        "epa_n": 70,
    }
    for k in px.COUNT_KEYS:
        row[f"off_{k}"] = 30.0
        row[f"off_{k}_ng"] = 25.0
    for k in px.OTHER_KEYS:
        row[f"off_{k}"] = 2.0
    row["off_pass_succ_ng"] = pts / 3
    return row


def _season(n_weeks: int = 6, score_shift: dict | None = None):
    """Four teams, round robin by week, Saturday 19:00 UTC kickoffs; plus one same-day noon-ET game."""
    teams = ["1", "2", "3", "4"]
    start = datetime(2019, 8, 31, 19, 0, tzinfo=UTC)
    games, extra, cohort = [], {}, []
    pairs = [("1", "2"), ("3", "4"), ("1", "3"), ("2", "4"), ("1", "4"), ("2", "3")]
    for w in range(n_weeks):
        kick = start + timedelta(days=7 * w)
        for j, (h, a) in enumerate(pairs[(2 * w) % 6 : (2 * w) % 6 + 2]):
            eid = f"g{w}{j}"
            hp, ap = 20.0 + 5 * int(h) + w, 17.0 + 2 * int(a)
            if score_shift and eid in score_shift:
                hp += score_shift[eid]
            g = bl.Game(eid, 2019, kick, h, a, False, hp, ap, "FBS-FBS")
            games.append(g)
            extra[(eid, h)] = _extra(eid, h, a, kick, hp)
            extra[(eid, a)] = _extra(eid, a, h, kick, ap)
            from model_prediction.features.cfb_features_v7 import decision_time_for

            cohort.append(
                {
                    "event_id": eid,
                    "season": 2019,
                    "week": w + 1,
                    "home_id": h,
                    "away_id": a,
                    "neutral": False,
                    "is_fcs": False,
                    "kickoff": kick,
                    "decision": decision_time_for(kick),
                    "postseason": False,
                    "game_class": "FBS-FBS",
                    "v71_mu": 3.0,
                    "v71_tot": 50.0,
                }
            )
    return teams, games, extra, cohort


def _library(score_shift: dict | None = None, extra_games: list | None = None) -> dict[str, dict]:
    _, games, extra, cohort = _season(score_shift=score_shift)
    games = games + (extra_games or [])
    mu = {c["event_id"]: 3.0 for c in cohort} | {f"{c['event_id']}#tot": 50.0 for c in cohort}
    state = bl.LibraryState(extra, mu, {})
    rows = list(bl.iter_library(games, cohort, state, _ctx()))
    return {r["event_id"]: r for r in rows}


def _same(a: dict, b: dict) -> bool:
    for k, x in a.items():
        y = b[k]
        if isinstance(x, float) and math.isnan(x):
            if not (isinstance(y, float) and math.isnan(y)):
                return False
        elif x != y:
            return False
    return True


# ------------------------------------------------------------------------------------------------ point in time
def test_same_day_earlier_game_is_not_admitted():
    from model_prediction.features.cfb_features_v7 import admitted, decision_time_for

    kick = datetime(2019, 9, 7, 23, 0, tzinfo=UTC)  # 19:00 ET
    dec = decision_time_for(kick)  # 08:00 ET same day
    noon = datetime(2019, 9, 7, 16, 0, tzinfo=UTC)  # same-day noon ET game
    assert not admitted(noon, dec)
    base = _library()
    noon_game = bl.Game(
        "noon", 2019, datetime(2019, 9, 7, 16, 0, tzinfo=UTC), "1", "9", False, 80.0, 0.0, "FBS-FBS"
    )
    with_noon = _library(extra_games=[noon_game])
    # g10/g11 kick 2019-09-07 19:00 UTC; the noon game is after their 08:00 ET decision -> rows unchanged
    assert _same(base["g10"], with_noon["g10"])
    # the next week's rows do see it
    assert not _same(base["g20"], with_noon["g20"])


def test_own_outcome_isolation():
    base = _library()
    pert = _library(score_shift={"g20": 30.0})
    assert _same(base["g20"], pert["g20"])  # the game's own row never reads its own score
    assert _same(base["g10"], pert["g10"])  # earlier rows unchanged
    assert not _same(base["g30"], pert["g30"])  # later rows do change


def test_lookahead_ignores_result_dependent_games():
    """A bowl or title game appended later never becomes a team's 'next game' (its existence is a result)."""
    _, games, _, _ = _season()
    nov = [
        bl.Game(
            f"n{k}",
            2019,
            datetime(2019, 11, 30, 17, 0, tzinfo=UTC),
            str(10 + k),
            str(40 + k),
            False,
            1,
            0,
            "",
        )
        for k in range(26)
    ]  # a full slate so the season's last full-slate date is 2019-11-30
    last = bl.Game(
        "last", 2019, datetime(2019, 11, 30, 20, 0, tzinfo=UTC), "1", "2", False, 20.0, 10.0, "FBS-FBS"
    )
    base, _ = bl.advance_next_opponents([*games, *nov, last], set())
    bowl = bl.Game(
        "bowl", 2019, datetime(2019, 12, 28, 20, 0, tzinfo=UTC), "1", "3", True, 30.0, 3.0, "FBS-FBS"
    )
    title = bl.Game(
        "ccg", 2019, datetime(2019, 12, 7, 20, 0, tzinfo=UTC), "1", "4", True, 30.0, 3.0, "FBS-FBS"
    )
    with_post, _ = bl.advance_next_opponents([*games, *nov, last, bowl, title], {"bowl"})
    assert base[("last", "1")] is None and with_post[("last", "1")] is None
    assert base == {k: v for k, v in with_post.items() if k[0] not in ("bowl", "ccg")}


def test_library_rows_hold_no_outcome_column():
    rows = _library()
    bad = {"margin", "total", "home_score", "away_score", "points_for", "points_against"}
    for r in rows.values():
        assert not bad & set(r)
        assert all("__" in k for k in r if k != "event_id")


def test_walk_refuses_original_inputs(tmp_path):
    original = REPO / "data" / "research" / "ncaaf_v7" / "team_game_pbp.jsonl"
    job = bl.WalkJob("t", "cfbd_portal", 0.5, 45.0, str(original), str(original))
    with pytest.raises(nc.PriorSeasonGuardError):
        bl.lab_walk(job)
    assert not bl.under_lab(original)
    assert bl.under_lab(nc.LAB_DIR / "feature_lab" / "walks" / "x")


def test_v2_cap_keeps_total_and_caps_difference():
    r = bl.transform_points({"points_for": 56, "points_against": 7}, "cap21", snapshot=False)
    assert r["points_for"] + r["points_against"] == 63
    assert r["points_for"] - r["points_against"] == 21
    r2 = bl.transform_points({"home_score": 10, "away_score": 17}, "cap21", snapshot=True)
    assert (r2["home_score"], r2["away_score"]) == (10, 17)
    r3 = bl.transform_points({"points_for": 40, "off_points_ng": 33}, "ng", snapshot=False)
    assert r3["points_for"] == 33


# ------------------------------------------------------------------------------------------------ feature maths
def test_ep_fit_ignores_non_train_plays():
    rng = np.random.default_rng(0)
    n = 3000
    st = np.zeros((n, 12))
    st[:, 2] = rng.integers(1, 5, n)
    st[:, 3] = rng.integers(1, 15, n)
    st[:, 4] = rng.integers(1, 99, n)
    st[:, 5] = rng.integers(0, 1800, n)
    st[:, 6] = rng.integers(-21, 21, n)
    st[:, 8] = np.where(st[:, 4] < 40, 7.0, np.where(st[:, 4] > 80, -3.0, 0.0))
    gidx = np.arange(n) // 30
    dates = np.array(["2019-09-01" if g < 60 else "2024-09-01" for g in range(n // 30)])
    tr1 = px.train_states(st, gidx, dates, "2022-09-17")
    st2 = st.copy()
    st2[gidx >= 60, 8] = 7.0  # change validation/holdout plays only
    tr2 = px.train_states(st2, gidx, dates, "2022-09-17")
    m1 = px.fit_ep(px.state_matrix(tr1), tr1[:, 8])
    m2 = px.fit_ep(px.state_matrix(tr2), tr2[:, 8])
    assert np.allclose(m1.coef, m2.coef) and np.allclose(m1.intercept, m2.intercept)


def test_ridge_recovers_planted_strengths():
    from scipy.stats import spearmanr

    rng = np.random.default_rng(3)
    n = 30
    off = rng.normal(0, 3, n)
    deff = rng.normal(0, 3, n)
    t, o, h, y = [], [], [], []
    for _ in range(12):
        perm = rng.permutation(n)
        for i in range(0, n, 2):
            a, b = perm[i], perm[i + 1]
            for x, z, s in ((a, b, 1), (b, a, -1)):
                t.append(x)
                o.append(z)
                h.append(s)
                y.append(25 + off[x] + deff[z] + 1.5 * s + rng.normal(0, 1))
    oo, dd, _mu, hh = bl.ridge_ratings(
        np.array(t), np.array(o), np.array(h, float), np.array(y), np.ones(len(y)), n, 1.0
    )
    assert spearmanr(oo, off)[0] > 0.95 and spearmanr(dd, deff)[0] > 0.95
    assert abs(hh - 1.5) < 0.3


def test_eb_shrink_small_denominator_more():
    league = 0.5
    small = bl.eb_rate(5, 5, league, 20)  # 5 of 5
    large = bl.eb_rate(60, 60, league, 20)  # 60 of 60
    assert abs(small - league) < abs(large - league)


def test_fumble_luck_zero_at_half():
    assert bl.fumble_luck(3, 6) == 0.0
    assert bl.fumble_luck(0, 0) == 0.0
    assert bl.fumble_luck(4, 6) > 0


def test_great_circle_known_pair():
    km = bl.haversine_km(40.7128, -74.0060, 34.0522, -118.2437)  # New York - Los Angeles ~3936 km
    assert abs(km - 3936) / 3936 < 0.01


def test_line_yards_and_punt_text():
    assert px.line_yards(-2) == pytest.approx(-2.4)
    assert px.line_yards(4) == 4
    assert px.line_yards(8) == pytest.approx(6.0)
    assert px.line_yards(30) == pytest.approx(7.0)
    assert px.punt_gross("J. Smith punt for 45 yds , fair catch") == 45


# ------------------------------------------------------------------------------------------------ evaluation
def _frame(n: int = 1500, planted: float = 0.0, seed: int = 1) -> tuple[ev.Frame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dates = np.array(
        [f"20{16 + i * 9 // n:02d}-{9 + (i // 60) % 3:02d}-{1 + (i // 4) % 28:02d}" for i in range(n)]
    )
    window = np.where(
        np.arange(n) < 0.6 * n, "train", np.where(np.arange(n) < 0.8 * n, "validation", "holdout")
    )
    feat = rng.normal(0, 1, n)
    x = pd.DataFrame({"N1__pass_sr__s": feat, "N1__rush_sr__s": rng.normal(0, 1, n)})
    mu = rng.normal(5, 8, n)
    close = mu + rng.normal(0, 2, n)
    margin = np.round(mu + planted * feat + rng.normal(0, 14, n))
    base = pd.DataFrame(
        {
            "event_id": [str(i) for i in range(n)],
            "v71_mu": mu,
            "v71_tot": np.full(n, 50.0),
            "v71_p_home_win": np.full(n, 0.6),
            "v71_p_home_cover": np.full(n, 0.5),
            "v71_p_over": np.full(n, 0.5),
            "v71_margin_sd": np.full(n, 15.0),
            "v71_total_sd": np.full(n, 14.0),
            "close_home_margin": close,
            "close_total": np.full(n, 50.5),
            "v5_mu": mu + 1,
            "v5_tot": np.full(n, 51.0),
        }
    )
    fr = ev.Frame(
        event_id=base["event_id"].to_numpy(),
        date=dates,
        season=np.array([int(d[:4]) for d in dates]),
        window=window,
        week=np.full(n, 6),
        is_fcs=np.zeros(n, bool),
        post=np.zeros(n, bool),
        x=x,
        base=base,
    )
    total = np.round(50 + rng.normal(0, 14, n))
    return fr, margin, total


def _n1_cand() -> ev.Cand:
    return ev.Cand(
        "a_spread",
        "N1",
        [{"cols": ["N1__pass_sr__s", "N1__rush_sr__s"], "model": "ridge", "alpha": a} for a in ev.ALPHAS],
    )


def test_planted_signal_passes_and_noise_fails():
    fr, margin, total = _frame(n=3000, planted=10.0)
    d = ev.Data(fr, margin, total)
    rows = ev.screen(d, [_n1_cand()])
    assert rows[0]["primary"]["ci95"][0] > 0
    ho = ev.holdout_scores(d, [_n1_cand()], {"a_spread": ["N1"]})
    assert ho["results"][0]["verdict"] == "IMPROVES-MODEL-PROVISIONAL"
    fr2, m2, t2 = _frame(n=3000, planted=0.0, seed=5)
    d2 = ev.Data(fr2, m2, t2)
    ho2 = ev.holdout_scores(d2, [_n1_cand()], {"a_spread": ["N1"]})
    assert ho2["results"][0]["verdict"] == "NO-IMPROVEMENT"


def test_prep_fitted_on_train_ignores_other_rows():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, (100, 3))
    x[5, 1] = np.nan
    p1 = ev.Prep().fit(x[:60])
    x2 = x.copy()
    x2[60:] = 99.0
    p2 = ev.Prep().fit(x2[:60])
    assert np.allclose(p1.mean, p2.mean) and np.allclose(p1.sd, p2.sd) and list(p1.ind) == list(p2.ind)
    fr, margin, total = _frame()
    d = ev.Data(fr, margin, total)
    c = _n1_cand()
    m1, _, _ = ev.fit_config(d, c, c.configs[0], None)
    fr.x.loc[fr.window != "train", "N1__pass_sr__s"] = 1e6
    m2, _, _ = ev.fit_config(d, c, c.configs[0], None)
    assert np.allclose(m1.prep.mean, m2.prep.mean) and np.allclose(m1.beta, m2.beta)


def test_shortlist_takes_at_most_three():
    rows = [
        {"cell": "a_spread", "candidate": f"N{i}", "primary": {"ci95": [0.01 * i, 1.0], "estimate": 0.1 * i}}
        for i in range(1, 7)
    ]
    rows.append({"cell": "a_spread", "candidate": "V1", "primary": {"ci95": [-0.1, 1.0], "estimate": 9.0}})
    s = ev.shortlist(rows)
    assert s["a_spread"] == ["N6", "N5", "N4"]
    assert all(len(v) <= 3 for v in s.values())


def test_fee_netted_roi_matches_cell_stats():
    from model_prediction.ncaab_first_sighting_report import cell_stats

    fr, margin, total = _frame()
    d = ev.Data(fr, margin, total)
    pred = np.where(np.arange(len(margin)) % 2 == 0, 3.0, -3.0)
    r = ev.bet_returns(d, "b_spread", pred, 2.0, ev.VERDICT_PRICE)
    yb = margin - fr.base["close_home_margin"].to_numpy()
    m = np.isfinite(r)
    won = np.where(pred > 0, yb > 0, yb < 0)[m]
    st = cell_stats([(bool(w), ev.VERDICT_PRICE) for w in won])
    assert abs(float(r[m].mean()) - st["roi_net"]) < 1e-9


def test_holm_and_verdict_rules():
    assert ev.holm([0.01, 0.04], m=15) == [0.15, 0.56]
    r = {
        "cell": "b_spread",
        "n_bets": 99,
        "primary": {"lower_bound": 1.0},
        "roi_net_verdict": {"lower_bound": 1.0},
    }
    assert ev.verdict(r) == "INSUFFICIENT-N"
    r["n_bets"] = 100
    assert ev.verdict(r) == "GO-PROVISIONAL"
    r["roi_net_verdict"]["lower_bound"] = -0.01
    assert ev.verdict(r) == "NO-GO"


def test_evaluate_guard_exits_2_and_second_read_refused(tmp_path, monkeypatch):
    rule = {"id": "x", "a": 1}
    rp, sp = tmp_path / "rule.json", tmp_path / "rule.sha256"
    rp.write_text(json.dumps(rule), encoding="utf-8")
    sp.write_text("0" * 64 + "  rule.json\n", encoding="utf-8")
    monkeypatch.setattr(ev, "RULE_PATH", rp)
    monkeypatch.setattr(ev, "RULE_SHA_PATH", sp)
    monkeypatch.setattr(ev, "HOLDOUT_JSON", tmp_path / "holdout.json")
    assert ev.cmd_verify_pin(None) == 2
    with pytest.raises(SystemExit) as e:
        ev.pin_guard()
    assert e.value.code == 2
    sp.write_text(nc.canonical_sha256(rule) + "  rule.json\n", encoding="utf-8")
    assert ev.cmd_verify_pin(None) == 0
    log = tmp_path / "read_log.jsonl"
    monkeypatch.setattr(ev, "READ_LOG", log)
    assert not ev.read_log_has("abc")
    log.write_text(json.dumps({"rule_sha256": "abc"}) + "\n", encoding="utf-8")
    assert ev.read_log_has("abc")


def test_card_prices_percent_or_cents_only():
    res = {
        "rule_sha256": "f" * 64,
        "status": "OK",
        "K_screen": 71,
        "K_h": 15,
        "verdicts": {c: "NO-GO" for c in ev.CELLS},
        "shortlist": {c: [] for c in ev.CELLS},
        "results": [
            {
                "cell": "b_spread",
                "candidate": "N1",
                "primary": {
                    "estimate": 0.1,
                    "ci95": [-0.1, 0.3],
                    "lower_bound": -0.2,
                    "p_one_sided": 0.2,
                    "holm_p_kh15": 1.0,
                    "n": 900,
                },
                "roi_net_verdict": {"estimate": -0.021, "lower_bound": -0.11},
                "n_bets": 420,
                "threshold": 3.0,
                "verdict": "NO-GO",
            }
        ],
        "references": {
            "margin_mae": {"v71_mu": 12.5, "v5_mu": 12.9, "close_home_margin": 12.0, "n_common": 1600},
            "total_mae": {"v71_tot": 13.2, "v5_tot": 13.6, "close_total": 12.8, "n_common": 1600},
        },
    }
    card = ev.render_card(res, {}, {"worst_share": 0.03, "leak_threshold_share": 0.1})
    nc.assert_no_american_odds(card)
    assert "52.75" in card and ev.CARRY_OVER in card
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.assert_no_american_odds(card + " -110")
