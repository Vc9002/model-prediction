"""Synthetic-data tests for scripts/nba_v10/error_diagnosis.py (quick task 261201-46q).

No test reads validation outcomes or the data root. The script is loaded under a unique module name
(research tests collide on bare sibling imports, observation 257).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from model_prediction.models.nba_player_v10 import PlayerV10Coefficients
from model_prediction.nba_replay_harness import _cluster_bootstrap

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "nba_v10" / "error_diagnosis.py"
_NAME = "nba_v10_error_diagnosis_under_test"


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(_NAME, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = module
    spec.loader.exec_module(module)
    return module


ed = _load()


# ---------------------------------------------------------------- bootstrap


def _synthetic_stats(n: int = 300, n_dates: int = 40) -> tuple[list[str], dict[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    dates = [
        f"2025-11-{1 + (i % n_dates):02d}" if i % n_dates < 28 else f"2025-12-{i % n_dates - 27:02d}"
        for i in range(n)
    ]
    x = rng.normal(0, 3, n)
    return dates, {"n": np.ones(n), "se": x**2, "s": x}


def test_bootstrap_parity_with_harness_cluster_bootstrap() -> None:
    dates, stats = _synthetic_stats()
    ref = _cluster_bootstrap(stats, dates, lambda s: math.sqrt(s["se"] / s["n"]), draws=2000, seed=20261120)
    boot = ed.make_boot(dates, draws=2000, seed=20261120)
    got = ed.boot_stat(boot, dates, stats, lambda s: np.sqrt(s["se"] / s["n"]))
    assert got.interval.estimate == ref.estimate
    assert got.interval.low == ref.low
    assert got.interval.high == ref.high
    ref2 = _cluster_bootstrap(stats, dates, lambda s: s["s"] / s["n"], draws=2000, seed=20261120)
    got2 = ed.boot_stat(boot, dates, stats, lambda s: s["s"] / s["n"])
    assert (got2.interval.estimate, got2.interval.low, got2.interval.high) == (
        ref2.estimate,
        ref2.low,
        ref2.high,
    )


def test_two_statistics_share_one_draw_matrix() -> None:
    dates, stats = _synthetic_stats()
    boot = ed.make_boot(dates, draws=500, seed=11)
    a = ed.boot_stat(boot, dates, stats, lambda s: s["s"] / s["n"])
    b = ed.boot_stat(boot, dates, stats, lambda s: 2.0 * s["s"] / s["n"])
    assert np.allclose(b.draws, 2.0 * a.draws, rtol=0, atol=1e-12)
    boot2 = ed.make_boot(dates, draws=500, seed=11)
    assert np.array_equal(boot.counts, boot2.counts)


def test_p_value_rules() -> None:
    b = 10_000
    assert ed.p_value(np.full(b, 0.5), 0.0, b) == pytest.approx(2.0 / (b + 1))
    rng = np.random.default_rng(3)
    assert ed.p_value(rng.normal(0, 1, b), 0.0, b) > 0.9
    assert ed.p_value(np.full(b, -1.0), 0.0, b) == pytest.approx(2.0 / (b + 1))
    assert ed.p_value(np.zeros(b), 0.0, b) == 1.0  # capped at 1
    assert ed.p_value(np.full(b, 1.2), 1.0, b) == pytest.approx(2.0 / (b + 1))


def test_benjamini_hochberg() -> None:
    assert ed.bh_reject([0.001, 0.01, 0.03, 0.2, 0.5], 0.10) == [True, True, True, False, False]
    assert ed.bh_reject([0.5, 0.6, 0.9], 0.10) == [False, False, False]
    # order is preserved for unsorted input
    assert ed.bh_reject([0.5, 0.001, 0.01], 0.10) == [False, True, True]
    # families are corrected separately
    f1 = ed.bh_reject([0.04, 0.5, 0.6, 0.7], 0.10)
    f2 = ed.bh_reject([0.04], 0.10)
    assert f1 == [False, False, False, False] and f2 == [True]


# ---------------------------------------------------------------- gains


def test_conservative_bound_and_gain() -> None:
    assert ed.conservative_bound(0.5, 2.0, 0.0) == 0.5
    assert ed.conservative_bound(-1.0, 0.3, 0.0) == 0.0
    assert ed.conservative_bound(-2.0, -0.4, 0.0) == -0.4
    assert ed.conservative_bound(1.1, 1.5, 1.0) == 1.1
    assert ed.conservative_bound(0.7, 0.9, 1.0) == 0.9
    assert ed.conservative_bound(0.9, 1.1, 1.0) == 1.0
    assert ed.gain_bias(0.25, 0.5) == pytest.approx(0.0625)
    assert ed.gain_bias(0.25, 0.0) == 0.0
    assert ed.gain_slope(0.3, 4.0) == pytest.approx(0.36)
    assert ed.delta_rmse(14.0, 0.0) == pytest.approx(0.0)
    assert ed.delta_rmse(14.0, 0.5) == pytest.approx(14.0 - math.sqrt(14.0**2 - 0.5))
    assert ed.delta_rmse(14.0, 1e9) == pytest.approx(14.0)  # never negative under the sqrt
    assert ed.gain_dispersion(1.0, 1.3) == 0.0
    assert ed.gain_dispersion(1.1, 1.3) > 0.0


def test_forward_n_min() -> None:
    rng = np.random.default_rng(5)
    d = rng.normal(-0.5, 4.0, 5000)
    out = ed.forward_n_min(d)
    g, s = -float(d.mean()), float(d.std(ddof=1))
    expected = max(300, math.ceil(((1.959964 + 0.841621) * s / g) ** 2))
    assert out["n_min"] == expected
    assert out["label"] == ""
    big = ed.forward_n_min(np.full(50, -100.0) + rng.normal(0, 1, 50))
    assert big["n_min"] == 300
    assert ed.forward_n_min(np.array([1.0, 2.0, 3.0, 4.0]))["label"] == "not powerable"
    raw = rng.normal(0.0, 5.0, 4000)
    huge = ed.forward_n_min(raw - raw.mean() - 0.05)
    assert huge["n_min"] > 1230 and huge["label"] == "NOT TESTABLE IN ONE REGULAR SEASON"


# ---------------------------------------------------------------- guards, PIT, cutpoints, identities


def test_holdout_guard_raises_or_counts(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text(
        json.dumps({"date": "2026-02-22", "event_id": "1"})
        + "\n"
        + json.dumps({"date": "2026-02-23", "event_id": "2"})
        + "\n",
        encoding="utf-8",
    )
    ledger = ed.HoldoutLedger()
    rows = ed.read_jsonl_guarded(p, ledger)
    assert [r["event_id"] for r in rows] == ["1"]
    assert ledger.skipped == 1 and ledger.seen == 0
    with pytest.raises(ValueError, match="2026-02-23"):
        ed.read_jsonl_guarded(p, ed.HoldoutLedger(), filter_holdout=False)
    with pytest.raises(ValueError, match="2026-02-23"):
        ed.assert_no_holdout([{"date": "2026-02-23"}], "x")


def _feat(eid: str, d: str, sy: int, home: str, away: str, st: str = "regular-season") -> dict[str, Any]:
    return {
        "event_id": eid,
        "date": d,
        "season_year": sy,
        "home_id": home,
        "away_id": away,
        "season_type": st,
    }


def test_early_counts_are_point_in_time() -> None:
    rows = [
        _feat("a", "2025-10-21", 2026, "H", "X"),
        _feat("b", "2025-10-23", 2026, "H", "Y"),
        _feat("c", "2025-10-23", 2026, "H", "Z"),  # same day as b: b never counts for c
        _feat("d", "2025-10-25", 2026, "H", "X", st="post-season"),  # postseason never counts later
        _feat("e", "2025-10-26", 2026, "H", "X"),
        _feat("f", "2024-10-26", 2025, "H", "X"),  # other season_year never counts
    ]
    out = ed.early_counts(rows)
    assert out["a"] == (0, 0)
    assert out["b"] == (1, 0)
    assert out["c"] == (1, 0)  # H played a only; b is same-day
    assert out["e"] == (3, 1)  # H: a, b, c ; X: a (d is postseason)
    assert out["f"] == (0, 0)


def test_cutpoints_come_from_train_window_only() -> None:
    rows = [
        {"date": f"2024-03-{d:02d}", "close_t": 200.0 + d, "poss_hat": 95.0 + d / 10} for d in range(1, 28)
    ]
    base = ed.compute_cutpoints(rows)
    extra = [{"date": "2025-12-01", "close_t": 999.0, "poss_hat": 120.0}] * 50
    extra += [{"date": "2026-01-05", "close_t": 1.0, "poss_hat": 50.0}] * 50
    after = ed.compute_cutpoints(rows + extra)
    assert base == after


def test_pace_efficiency_identity() -> None:
    rng = np.random.default_rng(1)
    for _ in range(50):
        actual = rng.uniform(180, 260)
        ap = rng.uniform(90, 110)
        pred = rng.uniform(190, 250)
        ph = rng.uniform(90, 110)
        pace, eff = ed.pace_eff_split(actual, ap, pred, ph)
        assert pace + eff == pytest.approx(actual - pred, abs=1e-9)


def test_readable_rule() -> None:
    assert not ed.is_readable(99, 30)
    assert not ed.is_readable(100, 19)
    assert ed.is_readable(100, 20)
    assert ed.is_readable(126, 16, key="D2/2026-02")  # pinned waiver, recorded as a deviation
    assert not ed.is_readable(99, 16, key="D2/2026-02")


# ---------------------------------------------------------------- hypotheses, candidates, ranking


def _h(tid: str, cell: str, kind: str, key: str, p: float, gain: float, family: str = "F2", **kw: Any) -> Any:
    return ed.Hypothesis(
        tid=tid,
        family=family,
        cell=cell,
        kind=kind,
        key=key,
        estimate=kw.get("estimate", 0.5),
        low=kw.get("low", 0.1),
        high=kw.get("high", 0.9),
        p=p,
        null=kw.get("null", 0.0),
        bound=kw.get("bound", 0.1),
        gain=gain,
        n_s=kw.get("n_s", 100),
    )


def _synthetic_hyps(surviving: set[str]) -> list[Any]:
    hyps = [
        _h("F2|bias|player_spread|overall", "player_spread", "bias", "overall", 0.001, 0.05),
        _h("F2|bias|player_spread|D6/home_fav", "player_spread", "bias", "D6/home_fav", 0.2, 0.01),
        _h("F2|bias|player_total|D3/no_b2b", "player_total", "bias", "D3/no_b2b", 0.01, 0.30),
        _h("F2|slope|player_total|BASE", "player_total", "slope", "BASE", 0.5, 0.0),
        _h("F2|slope|player_spread|STR", "player_spread", "slope", "STR", 0.3, 0.02),
        _h("F2|persist|player_spread|team", "player_spread", "persist", "team", 0.4, 0.0),
        _h("F2|disp|player_spread|overall", "player_spread", "disp", "overall", 0.6, 0.0, null=1.0),
        _h("F2|bias|v91_spread|overall", "v91_spread", "bias", "overall", 0.9, 0.0),
    ]
    for h in hyps:
        h.p = 0.001 if h.tid in surviving else max(h.p, 0.5)
    ed.apply_bh(hyps, 0.10)
    return hyps


def _d_for(h: Any, conservative: bool) -> np.ndarray:
    rng = np.random.default_rng(len(h.tid))
    return rng.normal(-0.2, 3.0, 800)


def test_ranked_mode_with_one_surviving_mean_test() -> None:
    hyps = _synthetic_hyps({"F2|bias|player_total|D3/no_b2b"})
    cands = ed.assemble_candidates(hyps, _d_for, lambda h: 18.9**2)
    sl = ed.shortlist(cands, hyps)
    assert sl["mode"] == "ranked"
    assert sl["ranked_mean"][0]["id"] == "C3"
    assert [c["id"] for c in sl["ranked_mean"]] == ["C3"]
    c3 = next(c for c in cands if c["id"] == "C3")
    assert (
        c3["sizing_test"] == "F2|bias|player_total|D3/no_b2b"
        and c3["sizing_basis"] == "bh_surviving_largest_gain"
    )
    c1 = next(c for c in cands if c["id"] == "C1")
    assert c1["sizing_basis"] == "smallest_p"  # nothing in C1 survives, so the smallest-p test sizes it
    assert c1["sizing_test"] == "F2|bias|player_spread|overall"
    assert sl["unranked"] == []


def test_ranked_mode_with_only_dispersion_surviving() -> None:
    hyps = _synthetic_hyps({"F2|disp|player_spread|overall"})
    for h in hyps:
        if h.kind == "disp":
            h.gain = 0.004
    cands = ed.assemble_candidates(hyps, _d_for, lambda h: 14.0**2)
    sl = ed.shortlist(cands, hyps)
    assert sl["mode"] == "ranked"
    assert sl["ranked_mean"] == []
    assert [c["id"] for c in sl["ranked_prob"]] == ["C8"]


def test_none_survive_lists_candidates_in_catalogue_order() -> None:
    hyps = _synthetic_hyps(set())
    cands = ed.assemble_candidates(hyps, _d_for, lambda h: 14.0**2)
    sl = ed.shortlist(cands, hyps)
    assert sl["mode"] == "none_survive"
    assert [c["id"] for c in sl["unranked"]] == [f"C{k}" for k in range(1, 9)]
    assert all("n_min" in c for c in sl["unranked"])
    assert sl["ranked_mean"] == [] and sl["ranked_prob"] == []


def test_upper_bound_candidates_are_never_ranked() -> None:
    hyps = _synthetic_hyps({"F2|bias|player_spread|overall"})
    cands = ed.assemble_candidates(hyps, _d_for, lambda h: 14.0**2)
    by = {c["id"]: c for c in cands}
    assert set(by) == {f"C{k}" for k in range(1, 11)}
    for cid in ("C9", "C10"):
        assert by[cid]["status"] == "upper_bound"
        assert by[cid]["n_min"] == 1230 and by[cid]["n_min_label"].startswith("a-priori")
    sl = ed.shortlist(cands, hyps)
    assert all(c["id"] not in ("C9", "C10") for c in sl["ranked_mean"] + sl["ranked_prob"] + sl["unranked"])


def test_every_candidate_has_a_forward_spec() -> None:
    hyps = _synthetic_hyps(set())
    cands = ed.assemble_candidates(hyps, _d_for, lambda h: 14.0**2)
    for c in cands:
        spec = c["forward_spec"]
        assert spec["version_id"] == f"nba-player-v10-c{c['id'][1:]}"
        assert spec["base_artifact_sha256"].startswith("945d35a7")
        assert "pass_rule" in spec and "paired" in spec["metric"]
        assert c["prior_tests"]


# ---------------------------------------------------------------- check()


def _compliant_report() -> str:
    parts = []
    for name in ed.REQUIRED_SECTIONS:
        parts.append(f"## {name}\n\nSome plain accuracy prose.\n")
    parts[1] += "\nInclusion: cohort C, n = 759.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    return "\n".join(parts)


def test_check_passes_on_compliant_fixture() -> None:
    assert ed.check_report(_compliant_report()) == []


def test_check_flags_each_failure() -> None:
    good = _compliant_report()
    assert any("missing section" in f for f in ed.check_report(good.replace("## Reading", "## Notes")))
    no_inclusion = good.replace("Inclusion: cohort C, n = 759.\n", "")
    assert any("Inclusion" in f for f in ed.check_report(no_inclusion))
    for bad in (
        "uses CLV here",
        "closing line value",
        "when it beats the market",
        "a clear Edge appears",
        "the lambda of the fit",
        "tries to out-predict the line",
        "the line sat at -110 today",
        "a price of +150",
    ):
        assert ed.check_report(good + "\n" + bad + "\n"), bad
    assert any("TO BE WRITTEN" in f for f in ed.check_report(good + "\nTO BE WRITTEN\n"))
    # normal numbers and dates are not odds-like tokens
    assert ed.check_report(good + "\nbias -0.77, dates 2025-11-03 to 2026-02-22, B = 10,000, n 1,230\n") == []


# ---------------------------------------------------------------- engine to renderer on a synthetic frame


def games_in_c(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [g for g in games if g["in_val"] and g["in_C"]]


def _synthetic_games() -> list[dict[str, Any]]:
    rng = np.random.default_rng(42)
    games: list[dict[str, Any]] = []
    val_days = [date(2025, 11, 3) + timedelta(days=i) for i in range(108)]
    w_days = [date(2024, 2, 1) + timedelta(days=i * 3) for i in range(160)]
    eid = 0
    for d, in_val, per_day in [(d, True, 11) for d in val_days] + [(d, False, 4) for d in w_days]:
        for _ in range(per_day):
            eid += 1
            h, a = rng.choice(30, 2, replace=False)
            close_m = float(np.round(rng.normal(0, 6) * 2) / 2)
            close_t = float(np.round(rng.normal(228, 8) * 2) / 2)
            eh, ea = int(rng.integers(0, 40)), int(rng.integers(0, 40))
            # a planted level error in early-season games so the surviving-test path is exercised
            y_m = close_m + rng.normal(-0.5, 13) + (4.0 if min(eh, ea) < 15 else 0.0)
            y_t = close_t + rng.normal(-0.5, 18)
            hs = (y_t + y_m) / 2
            av_m = close_m + rng.normal(0, 3)
            av_t = close_t + rng.normal(0, 4)
            g: dict[str, Any] = {
                "event_id": str(eid),
                "date": d.isoformat(),
                "home": f"Team{h}",
                "away": f"Team{a}",
                "home_id": str(h),
                "away_id": str(a),
                "home_score": hs,
                "away_score": hs - y_m,
                "season_type": "regular-season",
                "season_year": 2026 if d >= date(2025, 10, 1) else (2025 if d >= date(2024, 10, 1) else 2024),
                "playoff": False,
                "close_m": close_m,
                "close_t": close_t,
                "v9_m": close_m + rng.normal(0, 3),
                "v9_t": close_t + rng.normal(3, 4),
                "v9_p": float(np.clip(0.5 + close_m / 30 + rng.normal(0, 0.05), 0.02, 0.98)),
                "v9_msd": 14.0,
                "v9_tsd": 18.0,
                "v91_m": close_m + rng.normal(0, 3),
                "v91_t": close_t + rng.normal(0, 4),
                "v91_p": float(np.clip(0.5 + close_m / 30 + rng.normal(0, 0.05), 0.02, 0.98)),
                "v91_msd": 14.0,
                "v91_tsd": 18.0,
                "av_m": av_m,
                "av_t": av_t,
                "ex_m": av_m + rng.normal(0, 1),
                "ex_t": av_t + rng.normal(0, 1.5),
                "or_m": close_m + rng.normal(0, 2),
                "or_t": close_t + rng.normal(0, 3),
                "poss_hat": float(rng.normal(100.5, 2.5)),
                "actual_poss": float(rng.normal(100.5, 3.0)),
                "eff_base": 114.0,
                "home_b2b": bool(rng.random() < 0.15),
                "away_b2b": bool(rng.random() < 0.15),
                "home_3in4": bool(rng.random() < 0.2),
                "away_3in4": bool(rng.random() < 0.2),
                "early_home": eh,
                "early_away": ea,
                "in_val": in_val,
                "in_C": in_val,
                "y_m": y_m,
                "y_t": y_t,
                "STR": float(rng.normal(0, 5)),
                "REST_m": float(rng.normal(0, 1)),
                "AV_m": av_m - (av_m - 0.0),
                "BASE": float(rng.normal(215, 6)),
                "TEAM": float(rng.normal(0, 3)),
                "REST_t": float(rng.normal(-0.5, 0.5)),
                "AV_t": float(rng.normal(0, 1)),
                "MIN": float(rng.normal(0, 1)),
            }
            g["AV_m"] = g["av_m"] - g["ex_m"]
            g["AV_t"] = g["av_t"] - g["ex_t"]
            pace, eff = ed.pace_eff_split(g["y_t"], g["actual_poss"], g["av_t"], g["poss_hat"])
            g["PACE_ERR"], g["EFF_ERR"] = pace, eff
            if len(games) < 3 or (not in_val and eid % 20 == 0):
                # NO_CALL rows: no availability prediction, so no avail-dependent components
                for k in ("av_m", "av_t", "STR", "REST_m", "AV_m", "BASE", "TEAM", "REST_t", "AV_t", "MIN"):
                    g[k] = float("nan")
                g["PACE_ERR"] = g["EFF_ERR"] = float("nan")
                g["in_C"] = False
            games.append(g)
    return games


def test_engine_to_renderer_to_check_on_synthetic_frame() -> None:
    games = _synthetic_games()
    coefs = {
        v: PlayerV10Coefficients(
            variant=v,
            margin=(2.0, 0.9, 2.3, 0.2),
            total=(18.0, 0.92, -0.3, -0.6, -9.0),
            sigma_margin=13.5,
            sigma_total=18.4,
            n_margin=100,
            n_total=100,
        )
        for v in ("avail", "exavail", "oracle")
    }
    cuts = ed.compute_cutpoints(games)
    result = ed.analyze(
        games,
        cuts,
        coefs,
        {"close_m": 13.792, "close_t": 17.615},
        cv=None,
        openings={"2025": "2024-10-22", "2026": "2025-10-21"},
        draws=300,
        seed=5,
    )
    assert result["holdout_rows_seen"] == 0
    assert result["k_f1"] > 0 and result["k_f2"] > 0
    # TOO SMALL slices (and team / outcome rows) are shown but never tested or ranked
    status = {(x["cell"], x["key"]): x["status"] for x in result["slices"]}
    tested = [h for h in result["f1"] + result["f2"] if h["kind"] in ("bias", "gap")]
    assert tested and all(status[(h["cell"], h["key"])] == "readable" for h in tested)
    assert any(v == "TOO SMALL" for v in status.values())
    ids = {c["id"] for c in result["candidates"]}
    assert ids == {f"C{k}" for k in range(1, 11)}
    assert result["cohort_n"] == len(games_in_c(games))
    assert result["shortlist"]["mode"] == "ranked"  # the planted early-season level error survives BH
    assert any(h["bh"] and h["key"].startswith("D1/") for h in result["f2"])
    c2 = next(c for c in result["candidates"] if c["id"] == "C2")
    assert c2["n_surviving"] >= 1 and c2["sizing_basis"] == "bh_surviving_largest_gain"
    assert c2["n_min"] is not None and c2["gain"] > 0
    text = ed.render_report(result)
    assert "TO BE WRITTEN" in text  # hand-written sections stay placeholders until Task 3
    failures = ed.check_report(text)
    assert all("TO BE WRITTEN" in f for f in failures), failures
    filled = text.replace("TO BE WRITTEN", "Reading prose with plain numbers.")
    assert ed.check_report(filled) == []
    json.dumps(result, default=float)  # result.json must serialise
