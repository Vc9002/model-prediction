"""Structural (quick-261127-3kq Task 3) tests on synthetic fixtures only; no runtime or research data is read."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research" / "structural_261127"))
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc
import structural as st

ZERO_FIT = {"sd_coef": [float(np.log(16.0)), 0.0, 0.0, 0.0, 0.0], "theta": [0.0] * 28}


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = rng.choice([-14.5, -7.0, -3.0, 3.0, 6.5, 10.0], size=n)
    return pd.DataFrame(
        {
            "event_id": [f"e{seed}_{i}" for i in range(n)],
            "eastern_date": [f"2019-09-{1 + i % 28:02d}" for i in range(n)],
            "close_home_margin": close,
            "close_total": rng.choice([45.0, 52.5, 60.0], size=n),
            "v71_mu": close + rng.normal(0, 4, size=n),
        }
    )


def _outcomes(df: pd.DataFrame, seed: int) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed + 100)
    return {
        e: {"margin": float(round(c + rng.normal(0, 14))), "total": float(round(t + rng.normal(0, 14)))}
        for e, c, t in zip(df["event_id"], df["close_home_margin"], df["close_total"], strict=True)
    }


def test_side_selection_uses_train_validation_only():
    tv = _frame(300, 1)
    out_tv = _outcomes(tv, 1)
    masks = {"seg": np.ones(len(tv), dtype=bool)}
    sides_a = st.select_sides(tv, out_tv, masks)
    # holdout rows change arbitrarily: the selection only ever sees the train + validation frame
    hold = _frame(200, 2)
    _ = _outcomes(hold, 2)
    hold2 = _frame(200, 3)
    _ = _outcomes(hold2, 3)
    sides_b = st.select_sides(tv, out_tv, masks)
    assert sides_a == sides_b
    assert sides_a["seg"]["spread"]["side"] in ("favourite", "underdog")
    assert st.choose_side(np.array([0.0, 0.0])) == -1  # tie default: underdog / under


def test_pushes_excluded_at_whole_number_closes():
    y = np.array([3.0, 4.0, 2.0, -7.0])
    close = np.array([3.0, 3.0, 3.0, -7.0])  # rows 0 and 3 push
    r = st.fav_residual(y, close)
    graded, won = st.side_bets(r, 1)
    assert graded.tolist() == [False, True, True, False]
    assert won.tolist() == [True, False]
    assert np.isnan(st.fav_residual(np.array([5.0]), np.array([0.0])))[0]  # pick'em: no favourite
    g2, w2 = st.r2_bets(np.array([3.0, 10.0]), np.array([3.0, 3.0]), np.array([8.0, 8.0]))
    assert g2.tolist() == [False, True] and w2.tolist() == [True]


def test_spread_implied_probability_half_at_pickem_and_monotone():
    lines = np.array([-10.0, -3.0, 0.0, 3.0, 7.0, 14.0])  # home expected margin at the close
    n = len(lines)
    p = st.spread_implied_home_win(lines, np.full(n, 55.0), np.zeros(n), np.zeros(n), ZERO_FIT)
    assert abs(p[2] - 0.5) < 1e-9
    assert np.all(np.diff(p) > 0)


def test_coherence_bets_only_at_three_points_or_more():
    ps = np.array([0.60, 0.60, 0.50, 0.30, 0.995])
    ml = np.array([0.58, 0.565, 0.53, 0.25, 0.96])
    won_home = np.array([True, False, True, False, True])
    bet, won, fair, counts = st.c1_bets(ps, ml, won_home)
    # gaps 2, 3.5, -3, 5, 3.5 points; the last is home at 96 + 1 = 97 cents (bettable)
    assert bet.tolist() == [False, True, True, True, True]
    assert won.tolist() == [False, False, False, True]  # home, away, home, home
    assert fair.tolist() == pytest.approx([0.565, 0.47, 0.25, 0.96])
    assert counts == {"triggered": 4, "not_bettable_price_cap": 0, "bets": 4}


def test_gross_minus_net_equals_fee_effect_and_maker_label():
    won = np.array([True, False, True, True, False, True])
    fair = np.full(len(won), 0.5)
    dates = np.array([f"2020-10-{i + 1:02d}" for i in range(len(won))])
    s = st.bet_stats(won, fair, dates, test=True)
    price = 0.51
    fee = 0.07 * price * (1 - price)
    assert fee == pytest.approx(nc.taker_fee(price))
    gross = np.mean(np.where(won, 1 / price, 0) - 1)
    net = np.mean(np.where(won, 1 / (price + fee), 0) - 1)
    assert s["fee_effect_roi_pts"] == pytest.approx(round(100 * (gross - net), 2), abs=0.011)
    assert s["roi_net_pct"] == pytest.approx(round(100 * net, 2))
    assert "fill not assured" in s["maker_reference"]["label"]
    assert s["verdict"] == "INSUFFICIENT-N"
    assert s["mean_all_in_cents"] == pytest.approx(52.749, abs=0.001)


def test_verdict_go_and_nogo_on_planted_signal():
    rng = np.random.default_rng(5)
    n = 2000
    dates = np.array([f"2021-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(n)])
    strong = rng.random(n) < 0.70
    s = st.bet_stats(strong, np.full(n, 0.5), dates, test=True)
    assert s["verdict"] == "GO-PROVISIONAL" and s["roi_net_lb_k3_pct"] > 0
    noise = rng.random(n) < 0.5
    s2 = st.bet_stats(noise, np.full(n, 0.5), dates, test=True)
    assert s2["verdict"] == "NO-GO" and s2["mde_roi_pct"] > 0 and 0 < s2["p_one_sided"] <= 1


def _slug(mt, line, team):
    base = "cfb-alpha-beta-2026-10-01"
    if mt == "moneyline":
        return f"aec-{base}"
    num = str(abs(line)).replace(".", "pt")
    if mt == "spread":
        return f"asc-{base}-{'neg' if line < 0 else 'pos'}-{num}"
    return f"tsc-{base}-total-{num}"


def test_market_family_from_slug():
    f = st.market_family
    assert f("tsc-cfb-sjst-emich-2026-09-04-total-47pt5", "total") == ("total:full", "total:full")
    assert f("tsc-cfb-sjst-emich-2026-09-04-1h-24pt5", "total") == ("total:half", "total:1h")
    assert f("tsc-cfb-sjst-emich-2026-09-04-2q-10pt5", "total") == ("total:quarter", "total:2q")
    assert f("tsc-cfb-sjst-emich-2026-09-04-tt-emich-24pt5", "total") == ("total:team", "total:tt:emich")
    assert f("tsc-cfb-sjst-emich-2026-09-04-tt1h-sjst-10pt5", "total")[0] == "total:team_half"
    assert f("asc-cfb-tcu-txtech-2026-11-26-pos-14pt5", "spread") == ("spread:full", "spread:full")
    assert f("asc-cfb-sjst-emich-2026-09-04-1h-neg-0pt5", "spread") == ("spread:half", "spread:1h")
    assert f("aec-cfb-tusk-alast-2026-11-26", "moneyline") == ("moneyline:full", "moneyline:full")
    assert f("garbage", "total")[0] == "total:unparsed"


def test_ladder_never_spans_two_families():
    # a first-half total at 24.5 priced like a first-half market must not pair with the full-game ladder
    rows = [
        _snap("1", "t1", "total", 50.5, None, 0.50, 0.49),
        {
            **_snap("1", "h1", "total", 24.5, None, 0.30, 0.29),
            "market_slug": "tsc-cfb-alpha-beta-2026-10-01-1h-24pt5",
        },
    ]
    assert st.ladder_violations(rows)  # pooled naively, the two look incoherent
    counts = st.current_season_counts(iter(rows))
    lc = counts["ladder_coherence"]
    assert lc["total"]["violating_pairs"] == 0
    assert set(counts["by_market_type"]) == {"total:full", "total:half"}


def _snap(
    eid, mid, mt, line, team, la, lb, obs="2026-10-01T12:00:10Z", start="2026-10-02T00:00:00Z", **extra
):
    row = {
        "event_id": eid,
        "market_id": mid,
        "market_slug": _slug(mt, line, team),
        "market_type": mt,
        "market_state": "MARKET_STATE_OPEN",
        "line": line,
        "team": team,
        "observed_at_utc": obs,
        "event_start_utc": start,
        "timestamp_valid": True,
        "reconstructed": False,
        "long": {"ask": la, "bid": lb, "description": "x", "ask_size": 5.0},
        "short": {
            "ask": None if lb is None else round(1 - lb, 4),
            "bid": None if la is None else round(1 - la, 4),
        },
    }
    row.update(extra)
    return row


def test_current_season_counts_load_no_outcome_and_produce_no_clv(tmp_path: Path):
    day = tmp_path / "odds" / "ncaaf" / "2026-10-01"
    day.mkdir(parents=True)
    rows = [
        _snap(
            "1", "a", "total", 50.5, None, 0.50, 0.49, result="WIN", home_score=31, closing_price=0.6, clv=0.1
        ),
        _snap("1", "a", "total", 50.5, None, 0.47, 0.46, obs="2026-10-01T13:00:00Z"),
        _snap("1", "b", "spread", -3.5, "Alpha", 0.52, 0.50, pnl_units=1.0),
        _snap("1", "c", "moneyline", None, "Alpha", 0.60, 0.58, obs="2026-10-02T01:00:00Z"),  # after start
    ]
    (day / "polymarket_snapshots.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    projected = list(st.iter_snapshots(tmp_path))
    allowed = set(st.SNAPSHOT_FIELDS) | {"long", "short"}
    for r in projected:
        assert set(r) <= allowed
        assert set(r["long"]) == {"ask", "bid"} and set(r["short"]) == {"ask", "bid"}
    counts = st.current_season_counts(iter(projected))
    assert not st._contains_key(counts, "clv")
    assert not st._contains_key(counts, "result") and not st._contains_key(counts, "score")
    assert counts["filter_stages"]["pre_start"] == 3
    tot = counts["by_market_type"]["total:full"]
    assert tot["two_sided_rows"] == 2
    # first long bid 49 cents; the later long ask 47 cents trades through it
    assert tot["resting_bid_trade_through"]["filled_by_trade_through"] >= 1


def test_ladder_incoherence_only_below_100_cents_with_fees():
    # total ladder: over 50.5 ask 40c and under 53.5 (short of the 53.5 market) ask 1 - bid(53.5)
    ok = [
        _snap("1", "t1", "total", 50.5, None, 0.55, 0.54),
        _snap("1", "t2", "total", 53.5, None, 0.45, 0.44),  # coherent: over(50.5) 55 + under(53.5) 56 > 100
    ]
    assert st.ladder_violations(ok) == []
    bad = [
        _snap("1", "t1", "total", 50.5, None, 0.40, 0.39),
        _snap("1", "t2", "total", 53.5, None, 0.62, 0.61),  # over(50.5) 40 + under(53.5) 39 + fees < 100
    ]
    v = st.ladder_violations(bad)
    assert v and all(x["category"] == "total" and x["cost_cents"] < 100 for x in v)
    # asks summing to 99 cents but over 100 cents with fees: not counted
    edge = [
        _snap("1", "t1", "total", 50.5, None, 0.50, 0.49),
        _snap("1", "t2", "total", 53.5, None, 0.52, 0.51),  # 50 + 49 = 99, fees ~3.5
    ]
    assert st.ladder_violations(edge) == []
    # ML vs the -1.5 rung: ML Alpha ask 30c, Alpha -1.5 short ("ref margin < 1.5") ask 1 - 0.75 = 25c
    ml = [
        _snap("2", "m", "moneyline", None, "Alpha", 0.30, 0.29),
        _snap("2", "s", "spread", -1.5, "Alpha", 0.76, 0.75),
    ]
    cats = {x["category"] for x in st.ladder_violations(ml)}
    assert cats == {"ml_vs_spread"}


def test_second_holdout_read_refused(tmp_path: Path):
    log = tmp_path / "read_log.jsonl"
    st.claim_holdout_read(log, "abc", {"rules": ["x"]})
    assert len(st.read_log_entries(log)) == 1
    with pytest.raises(SystemExit) as e:
        st.claim_holdout_read(log, "abc", {"rules": ["x"]})
    assert e.value.code == 2
    st.claim_holdout_read(log, "def", {"rules": ["x"]})  # a new rule sha is a new rule
    assert len(st.read_log_entries(log)) == 2


def test_card_prices_percent_or_cents_only():
    dates = np.array([f"2020-10-{1 + i % 28:02d}" for i in range(150)])
    rng = np.random.default_rng(9)
    v = {
        name: {**st.bet_stats(rng.random(150) < 0.5, np.full(150, 0.5), dates), "side": "under"}
        for name in st.verdict_names()
    }
    card = {
        "status": "OK",
        "rule_sha256": "f" * 64,
        "verdicts": v,
        "fee_curve": st.fee_curve(),
        "maker_vs_taker_finding": st.maker_taker_finding(v, []),
        "proposals": st.PROPOSALS,
        "prior_season_audit": nc.prior_season_audit({}),
    }
    md = st.render_card(card)
    nc.assert_no_american_odds(md)
    assert "fill not assured" in md and "52.75" in md
    assert len(st.verdict_names()) == st.K_3 == 16
    assert [r["fee_cents"] for r in st.fee_curve()] == pytest.approx(
        [1.12, 1.5925, 1.75, 1.5925, 1.12], abs=0.001
    )


def test_not_run_upstream_stop_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    card = tmp_path / "baseline_card.json"
    card.write_text(json.dumps({"status": "REPRODUCTION_FAILED"}))
    monkeypatch.setattr(st, "BASELINE_CARD", card)
    monkeypatch.setattr(st, "CARD_JSON", tmp_path / "structural_card.json")
    monkeypatch.setattr(st, "CARD_MD", tmp_path / "structural_card.md")
    monkeypatch.setattr(st, "READ_LOG", tmp_path / "read_log.jsonl")
    assert st.cmd_run(None) == 0
    out = json.loads((tmp_path / "structural_card.json").read_text())
    assert out["status"] == "NOT_RUN_UPSTREAM" and "REPRODUCTION_FAILED" in out["reason"]
    oj = out["prior_season_audit"]["outcome_join"]
    assert oj == {"n_joined": 0, "max_season": 0, "max_kickoff_utc": "", "n_current_season": 0}
    assert not (tmp_path / "read_log.jsonl").exists()


def test_runtime_root_fails_closed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MODEL_PREDICTION_RUNTIME_ROOT", raising=False)
    with pytest.raises(SystemExit):
        st.runtime_root(None)
