"""Tests of the scoring code on made-up data only; no real game is loaded."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from scripts.nba_research.overhaul_261221 import evaluate as ev

NAN = np.nan


def game_row(event_id: str, **over: Any) -> dict[str, Any]:
    row = {
        "event_id": event_id,
        "date_et": "2026-01-05",
        "season": 2026,
        "phase": "mid",
        "margin": 5.0,
        "total": 220.0,
        "x_margin": 3.5,
        "x_total": 225.5,
        "x_src_margin": "books",
        "x_src_total": "books",
        "b2b_any": 0.0,
        "injury_covered": 1.0,
    }
    return row | over


def forecast_row(event_id: str, name: str, **over: Any) -> dict[str, Any]:
    return {"event_id": event_id, "name": name} | dict.fromkeys(ev.VALUE_COLUMNS, NAN) | over


def small_case() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = pd.DataFrame(
        [
            game_row("1", margin=5.0, total=220.0, x_margin=3.5, x_total=225.5),
            game_row("2", margin=-4.0, total=230.0, x_margin=-4.0, x_total=230.0),  # both push
            game_row("3", margin=10.0, total=240.0, x_margin=2.0, x_total=231.0, date_et="2026-01-06"),
        ]
    )
    forecasts = pd.DataFrame(
        [
            forecast_row("1", "a", p_home=0.8, margin_point=2.0, total_point=224.0, p_cover=0.6, p_over=0.3),
            forecast_row("2", "a", p_home=0.5, margin_point=-1.0, total_point=228.0, p_cover=0.7, p_over=0.7),
            forecast_row("3", "a", p_home=0.0, margin_point=13.0, total_point=NAN, p_cover=0.5, p_over=NAN),
            forecast_row("1", "b", p_home=0.6, margin_point=4.0, log_pmf=-7.0),
        ]
    )
    return games, forecasts


def test_losses_by_hand() -> None:
    games, forecasts = small_case()
    out = ev.losses(games, forecasts)
    a = out[out["name"] == "a"].set_index("event_id")
    assert a.loc["1", "brier"] == pytest.approx(0.04)
    assert a.loc["1", "logloss"] == pytest.approx(-np.log(0.8))
    assert a.loc["3", "logloss"] == pytest.approx(-np.log(1e-6))  # clipped for the log loss only
    assert a.loc["3", "brier"] == pytest.approx(1.0)
    assert list(a["winner"]) == [1.0, 0.5, 0.0]
    assert list(a["err_margin"]) == [3.0, -3.0, -3.0]
    assert list(a["abs_margin"]) == [3.0, 3.0, 3.0]
    assert list(a["sq_margin"]) == [9.0, 9.0, 9.0]
    assert a.loc["1", "cover_brier"] == pytest.approx(0.16) and a.loc["1", "cover_side"] == 1.0
    assert a.loc["1", "over_brier"] == pytest.approx(0.09) and a.loc["1", "over_side"] == 1.0
    assert a.loc["2", ["cover_brier", "cover_side", "over_brier", "over_side"]].isna().all()
    assert a.loc["3", "cover_side"] == 0.5
    assert a.loc["3", ["abs_total", "err_total", "over_brier", "over_side"]].isna().all()


def test_missing_forecast_is_neither_hit_nor_miss() -> None:
    games, forecasts = small_case()
    b = ev.losses(games, forecasts).query("name == 'b'").set_index("event_id")
    assert len(b) == 3
    assert b.loc[["2", "3"], list(ev.LOSS_COLUMNS)].isna().all().all()
    assert b.loc["1", ["cover_side", "over_side"]].isna().all()
    assert b.loc["1", "log_pmf"] == -7.0
    table = ev.summary(games, forecasts).set_index(["name", "market"])
    assert table.loc[("b", "home"), "n"] == 1 and table.loc[("b", "home"), "winner"] == 1.0
    assert table.loc[("b", "total"), "n"] == 0 and np.isnan(table.loc[("b", "total"), "mae"])
    assert table.loc[("a", "total"), "n"] == 2
    assert ("a", "joint") not in table.index and table.loc[("b", "joint"), "primary"] == -7.0


def test_summary_by_hand() -> None:
    games, forecasts = small_case()
    table = ev.summary(games, forecasts).set_index(["name", "market"])
    home, margin, total = (table.loc[("a", m)] for m in ev.MARKETS)
    assert home["n"] == 3 and home["brier"] == pytest.approx((0.04 + 0.25 + 1.0) / 3)
    assert home["winner"] == pytest.approx(0.5)
    assert margin["mae"] == pytest.approx(3.0) and margin["rmse"] == pytest.approx(3.0)
    assert margin["bias"] == pytest.approx(-1.0)
    assert margin["n_cover"] == 2 and margin["cover_brier"] == pytest.approx((0.16 + 0.25) / 2)
    assert margin["cover_side"] == pytest.approx(0.75)
    assert total["mae"] == pytest.approx(3.0) and total["bias"] == pytest.approx(-1.0)
    assert total["rmse"] == pytest.approx(np.sqrt((16 + 4) / 2))
    assert total["n_over"] == 1


def test_bad_input_raises() -> None:
    games, forecasts = small_case()
    with pytest.raises(ValueError, match="repeated"):
        ev.losses(games, pd.concat([forecasts, forecasts.iloc[:1]]))
    with pytest.raises(ValueError, match="repeated event_id"):
        ev.losses(pd.concat([games, games.iloc[:1]]), forecasts)
    for column, value in (("log_pmf", -np.inf), ("p_home", 1.2)):
        bad = forecasts.copy()
        bad.loc[0, column] = value
        with pytest.raises(ValueError):
            ev.losses(games, bad)


def test_ece_and_slope_match_the_study_definitions() -> None:
    # bins [0.1, 0.2): p 0.15 twice, one hit; last bin closed: p 1.0 (clipped) hit
    assert ev.ece([0.15, 0.15, 1.0, NAN], [1, 0, 1, 1]) == pytest.approx((2 * 0.35 + 1e-6) / 3)
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 2000)
    y = (rng.random(2000) < p**1.3 / (p**1.3 + (1 - p) ** 1.3)).astype(float)
    fit = ev.calibration_slope(p, y, rng.integers(0, 100, 2000).astype(str))
    z = np.log(p / (1 - p)).reshape(-1, 1)
    reference = LogisticRegression(C=1e6, max_iter=500, tol=1e-10).fit(z, y.astype(int))
    assert fit.slope == pytest.approx(float(reference.coef_[0, 0]), abs=1e-4)
    assert fit.low < fit.slope < fit.high


@pytest.mark.parametrize(
    ("p", "y"),
    [
        ([0.3, 0.7, 0.6], [1, 1, 1]),  # one class
        ([0.5, 0.5, 0.5], [1, 0, 1]),  # constant forecast
        ([0.2, 0.3, 0.7, 0.8], [0, 0, 1, 1]),  # separated
        ([NAN], [1]),
    ],
)
def test_slope_is_nan_where_no_fit_exists(p: list[float], y: list[int]) -> None:
    fit = ev.calibration_slope(p, y, [str(i) for i in range(len(p))])
    assert np.isnan([fit.slope, fit.low, fit.high]).all()


def test_paired_by_hand() -> None:
    a = [2.0, 4.0, 6.0, NAN, 1.0]
    b = [1.0, 1.0, 1.0, 1.0, NAN]
    days = ["d1", "d1", "d2", "d2", "d3"]
    out = ev.paired(a, b, days, draws=200)
    assert out.n == 3 and out.diff == pytest.approx(3.0)
    assert out.p == pytest.approx(1 / 200)  # every draw above zero: floor
    assert 2.0 <= out.low <= out.high <= 5.0
    assert ev.paired(b, a, days, draws=200).diff == pytest.approx(-3.0)
    same = ev.paired(a, a, days, draws=200)
    assert same.diff == 0 and same.p == 1.0
    one_date = ev.paired([1.0, 2.0], [0.0, 0.0], ["d", "d"])
    assert one_date.n == 2 and np.isnan([one_date.low, one_date.high, one_date.p]).all()
    assert ev.paired([NAN], [1.0], ["d"]).n == 0


def test_paired_resamples_whole_dates() -> None:
    rng = np.random.default_rng(3)
    days = np.sort(rng.integers(0, 40, 300)).astype(str)
    diff = rng.normal(0.1, 1, 300)
    names = np.unique(days)
    pick = np.random.default_rng(20261207).integers(0, len(names), size=(500, len(names)))
    means = [np.concatenate([diff[days == names[i]] for i in row]).mean() for row in pick]
    out = ev.paired(diff, np.zeros(300), days, draws=500)
    assert [out.low, out.high] == pytest.approx(list(np.percentile(means, [2.5, 97.5])))
    assert out.p == pytest.approx(
        max(2 * min(np.mean(np.array(means) <= 0), np.mean(np.array(means) >= 0)), 1 / 500)
    )


def test_holm_worked_example() -> None:
    assert ev.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert ev.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    out = ev.holm([0.01, NAN, 0.02])
    assert out[0] == pytest.approx(0.03) and np.isnan(out[1]) and out[2] == pytest.approx(0.04)


def clustered_dates(rng: np.random.Generator, dates: int) -> np.ndarray:
    return np.repeat(np.arange(dates), rng.integers(1, 12, dates))


def test_paired_interval_covers_about_95_percent() -> None:
    rng = np.random.default_rng(11)
    hits = 0
    for _ in range(300):
        day = clustered_dates(rng, 120)
        diff = -0.3 + rng.normal(0, 0.8, 120)[day] + rng.normal(0, 2, day.size)
        out = ev.paired(diff, np.zeros(day.size), day, draws=800)
        hits += out.low <= -0.3 <= out.high
    print(f"paired coverage {hits / 300:.3f}")
    assert 0.91 <= hits / 300 <= 0.985


def test_slope_interval_covers_about_95_percent() -> None:
    rng = np.random.default_rng(12)
    hits = naive = 0
    for _ in range(300):
        day = clustered_dates(rng, 150)
        # the forecast and the shared shock both move by date, which is what clustering has to absorb
        p = norm.cdf(rng.normal(0, 0.5, 150)[day] + rng.normal(0, 0.5, day.size))
        u = norm.cdf(np.sqrt(0.3) * rng.normal(0, 1, 150)[day] + np.sqrt(0.7) * rng.normal(0, 1, day.size))
        y = (u < p).astype(float)
        fit = ev.calibration_slope(p, y, day)
        hits += fit.low <= 1 <= fit.high
        alone = ev.calibration_slope(p, y, np.arange(day.size))
        naive += alone.low <= 1 <= alone.high
    print(f"slope coverage {hits / 300:.3f} (by game: {naive / 300:.3f})")
    assert 0.91 <= hits / 300 <= 0.985
    assert naive < hits


def test_ladder_by_hand() -> None:
    games = pd.DataFrame(
        [game_row(str(i), margin=m, x_margin=0.0) for i, m in enumerate([-9.0, -4.0, 1.0, 9.0])]
    )
    forecasts = pd.DataFrame(
        [forecast_row(str(i), "a", p_cover=0.4, p_m_m4=0.9, p_m_p8=0.2) for i in range(4)]
    )
    rows = ev.ladder(games, forecasts).query("market == 'margin'").set_index("step")
    assert rows.loc[0, "n"] == 4 and rows.loc[0, "observed"] == 0.5
    assert rows.loc[0, "gap"] == pytest.approx(-0.1)
    assert rows.loc[-4, "n"] == 3 and rows.loc[-4, "observed"] == pytest.approx(2 / 3)  # one push
    assert rows.loc[8, "observed"] == 0.25 and rows.loc[8, "forecast"] == pytest.approx(0.2)
    assert rows.loc[4, "n"] == 0 and np.isnan(rows.loc[4, "gap"])


def test_groups_boundaries_and_unknowns() -> None:
    lines = [0.0, 3.0, -3.5, 6.5, 7.0, -10.0, 10.5, NAN]
    totals = [224.5, 225.0, 235.0, 235.5, 200.0, 230.0, 240.0, NAN]
    games = pd.DataFrame(
        [game_row(str(i), x_margin=m, x_total=t) for i, (m, t) in enumerate(zip(lines, totals, strict=True))]
    )
    games.loc[7, ["injury_covered", "b2b_any"]] = NAN
    out = ev.groups(games)
    assert list(out["margin_line"]) == ["0-3", "0-3", "3.5-6.5", "3.5-6.5", "7-10", "7-10", "over 10", None]
    assert list(out["total_line"])[:4] == ["under 225", "225-235", "225-235", "over 235"]
    assert out["total_line"].iloc[7] is None and out["home_favourite"].iloc[7] is None
    assert list(out["home_favourite"])[:3] == ["no", "yes", "no"]
    assert out["back_to_back"].iloc[7] is None and out["injury_reports"].iloc[7] == "not both"
    assert out["season_part"].iloc[0] == "2026" and out["month"].iloc[0] == "2026-01"


def test_group_table_by_hand() -> None:
    games = pd.DataFrame(
        [
            game_row(str(i), margin=0.5 + i, b2b_any=float(i < 2), date_et=f"2026-01-0{i + 1}")
            for i in range(5)
        ]
    )
    forecasts = pd.DataFrame(
        [forecast_row(str(i), "a", margin_point=0.5 + i - 1.0) for i in range(5)]
        + [forecast_row(str(i), "b", margin_point=0.5 + i - (NAN if i == 4 else 3.0)) for i in range(5)]
    )
    table = ev.group_table(games, forecasts, "a", "b", market="margin").set_index(["group", "value"])
    yes, no = table.loc[("back_to_back", "yes")], table.loc[("back_to_back", "no")]
    assert (yes["n"], no["n"]) == (2, 2)  # the game without b's forecast is left out of both means
    assert yes["candidate_mean"] == 1.0 and yes["reference_mean"] == 3.0 and yes["diff"] == -2.0
    assert ("source_margin", "books") in table.index and "source_total" not in table.index.levels[0]


# --- the pass rule on a made-up season
#
# Six games a date, twenty dates a month, eight months, 960 games. Within a date the result minus the line
# takes six evenly spread values, so every ladder rate is exact (5/6 ... 1/6), and the home side wins
# two thirds of the games it is favoured in and one third otherwise. Each forecaster's point forecast is
# the result minus a chosen error, so every loss is known and each rule can be broken alone.

MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-11", "2026-12"]
PHASES = ["early", "early", "mid", "mid", "late", "late", "early", "early"]
GAMES = 960
DATE = np.arange(GAMES) // 6
SLOT = np.arange(GAMES) % 6
MONTH = DATE // 20
SIGN = np.where(SLOT % 2 == 0, 1.0, -1.0)
FAVOURITE = DATE % 2 == 0
RATES = np.array([5, 4, 3, 2, 1]) / 6
CALIBRATED = np.where(FAVOURITE, 2 / 3, 1 / 3)
# one of each pair of spread values, so the home side wins back-to-back games at the same rate as the rest
BACK_TO_BACK = np.isin(SLOT, [0, 3, 4])


def world() -> pd.DataFrame:
    x_margin = np.where(FAVOURITE, 4.0, -4.0)
    month = np.array(MONTHS)[MONTH]
    return pd.DataFrame(
        {
            "event_id": [f"{i:05d}" for i in range(GAMES)],
            "date_et": [f"{m}-{d % 20 + 1:02d}" for m, d in zip(month, DATE, strict=True)],
            "season": np.where(MONTH < 6, 2026, 2027),
            "phase": np.array(PHASES)[MONTH],
            "margin": x_margin + np.array([-10, -6, -2, 2, 6, 10.0])[SLOT],
            "total": 230.0 + np.array([-15, -9, -3, 3, 9, 15.0])[SLOT],
            "x_margin": x_margin,
            "x_total": 230.0,
            "x_src_margin": "books",
            "x_src_total": "books",
            "b2b_any": BACK_TO_BACK.astype(float),
            "injury_covered": 1.0,
        }
    )


def forecaster(
    games: pd.DataFrame,
    name: str,
    *,
    p_home: Any,
    margin_error: Any,
    total_error: Any,
    **over: Any,
) -> pd.DataFrame:
    data = {
        "event_id": games["event_id"],
        "name": name,
        "p_home": p_home,
        "margin_point": games["margin"] - margin_error,
        "total_point": games["total"] - total_error,
    }
    for steps in ev.LADDER.values():
        data |= {column: rate for (_, column), rate in zip(steps, RATES, strict=True)}
    return pd.DataFrame(data | over)


def cast(games: pd.DataFrame, *, candidate: dict | None = None, line: dict | None = None) -> pd.DataFrame:
    """Champion, candidate and line; the line has the candidate's losses unless told otherwise."""
    own = {"p_home": CALIBRATED, "margin_error": 9.5 * SIGN, "total_error": 15.0 * SIGN} | (candidate or {})
    champion = {
        "p_home": np.where(FAVOURITE, 0.52, 0.48),
        "margin_error": 10 * SIGN,
        "total_error": 16 * SIGN,
    }
    return pd.concat(
        [
            forecaster(games, "champion", **champion),
            forecaster(games, "W", **own),
            forecaster(games, "line", **(own | (line or {}))),
            forecaster(games, "anchor", **own),
        ],
        ignore_index=True,
    )


def outcome_map(verdict: dict) -> dict[str, list[int]]:
    """Failed rule numbers per market."""
    return {
        market: [n for n, rule in entry["rules"].items() if rule["passed"] is False]
        for market, entry in verdict.items()
    }


def check(forecasts: pd.DataFrame, failed: dict[str, list[int]], kind: str = "main") -> dict:
    out = ev.verdict_1(world(), forecasts, "W", kind=kind, draws=1000)
    expected = {m: failed.get(m, []) for m in ev.MARKETS}
    assert outcome_map(out) == expected
    assert {m: out[m]["passed"] for m in ev.MARKETS} == {m: not expected[m] for m in ev.MARKETS}
    return out


def test_all_rules_pass_and_apply_as_listed() -> None:
    out = check(cast(world()), {})
    applies = {m: [n for n, r in out[m]["rules"].items() if r["applies"]] for m in ev.MARKETS}
    assert applies == {
        "home": [1, 2, 3, 6, 7],
        "margin": [1, 2, 3, 4, 5, 6, 7],
        "total": [1, 2, 3, 4, 5, 6, 7],
    }
    assert all(out[m]["n"] == GAMES for m in ev.MARKETS)
    rules = out["margin"]["rules"]
    assert rules[1]["diff"] == pytest.approx(-0.5) and rules[1]["p_holm"] == pytest.approx(3 / 1000)
    assert (rules[2]["months_better"], rules[2]["months_counted"]) == (8, 8)
    assert rules[3]["max_abs_gap"] == pytest.approx(0, abs=1e-9)
    assert rules[7]["n_groups_tested"] >= 8
    own = check(cast(world()), {}, kind="own")
    assert own["home"]["rules"][6] == {"applies": False, "passed": None}
    text = ev.verdict_markdown(out)
    assert "| margin | all | PASS |" in text and "FAIL" not in text


def test_only_rule_1_fails() -> None:
    swing = np.where(DATE % 4 < 2, 2.0, -2.0)  # balanced against the favourite flag, which is DATE % 2
    out = check(cast(world(), candidate={"margin_error": (9.9 + swing) * SIGN}), {"margin": [1]})
    rule = out["margin"]["rules"][1]
    assert rule["diff"] == pytest.approx(-0.1) and rule["low"] < 0 < rule["high"]


def test_only_rule_2_fails() -> None:
    lost = np.isin(MONTH, [0, 2, 4])  # months of 120 games, so no group of 150 or more turns worse
    error = np.where(lost, 10.5, 9.1) * SIGN
    out = check(cast(world(), candidate={"margin_error": error}), {"margin": [2]})
    rule = out["margin"]["rules"][2]
    assert (rule["months_better"], rule["months_counted"]) == (5, 8)
    assert all(s["diff"] < 0 for s in rule["seasons"].values())


def test_rule_2_needs_both_season_parts_and_counts_only_full_months() -> None:
    error = np.where(MONTH >= 6, 10.2, 9.0) * SIGN
    out = ev.verdict_1(
        world(), cast(world(), candidate={"margin_error": error}), "W", kind="main", draws=1000
    )
    rule = out["margin"]["rules"][2]
    assert rule["months_better"] == 6 and not rule["passed"]  # 6 of 8, but 2027 is worse
    games = world()
    keep = ~((MONTH == 0) & (DATE % 20 >= 9))  # 54 games left in the first month
    forecasts = cast(games)
    out = ev.verdict_1(games[keep], forecasts, "W", kind="main", draws=1000)
    rule = out["margin"]["rules"][2]
    assert rule["months_counted"] == 7 and rule["months"]["2025-11"] == {
        "n": 54,
        "diff": -0.5,
        "counted": False,
    }


def test_only_rule_3_fails_for_the_ladder_and_the_slope() -> None:
    shifted = {"p_m_p4": np.full(GAMES, RATES[3] + 0.05)}
    out = check(cast(world(), candidate=shifted), {"margin": [3]})
    assert out["margin"]["rules"][3]["max_abs_gap"] == pytest.approx(0.05)
    forecasts = cast(world(), candidate={"p_home": np.where(FAVOURITE, 0.75, 0.25)})
    forecasts.loc[forecasts["name"] == "champion", "p_home"] = 0.5  # calibrated but blunt
    out = check(forecasts, {"home": [3]})
    rule = out["home"]["rules"][3]
    assert rule["slope"] == pytest.approx(np.log(2) / np.log(3)) and rule["slope_high"] < 1
    assert rule["ece_candidate"] > rule["ece_champion"]
    # a lower ECE than the champion's rescues the same slope
    forecasts.loc[forecasts["name"] == "champion", "p_home"] = np.where(FAVOURITE, 0.9, 0.1)
    out = ev.verdict_1(world(), forecasts, "W", kind="main", draws=1000)
    assert out["home"]["rules"][3]["passed"] and not out["home"]["rules"][3]["slope_ok"]


def test_only_rule_4_fails() -> None:
    out = check(cast(world(), candidate={"margin_error": 1.2 + 9 * SIGN}), {"margin": [4]})
    assert out["margin"]["rules"][4]["bias"] == pytest.approx(1.2)


def test_only_rule_5_fails() -> None:
    noisy = {"p_cover": 0.5 + np.where(DATE % 4 < 2, 0.1, -0.1) * np.where(SLOT < 3, 1, -1)}
    out = check(cast(world(), candidate=noisy), {"margin": [5]})
    assert out["margin"]["rules"][5]["diff"] > 0.001


def test_only_rule_6_fails_and_only_for_the_main_forecast() -> None:
    sharper = {"margin_error": 9.0 * SIGN}
    out = check(cast(world(), line=sharper), {"margin": [6]})
    assert out["margin"]["rules"][6]["diff"] == pytest.approx(0.5)
    check(cast(world(), line=sharper), {}, kind="own")


def test_only_rule_7_fails() -> None:
    error = np.where(BACK_TO_BACK, 10.5, 9.0) * SIGN  # worse on every back-to-back game, better elsewhere
    out = check(cast(world(), candidate={"margin_error": error}), {"margin": [7]})
    failed = out["margin"]["rules"][7]["failed"]
    assert [(r["group"], r["value"], r["n"]) for r in failed] == [("back_to_back", "yes", 480)]


def limit_case(market: str, rule: int, amount: float) -> pd.DataFrame:
    """A cast whose candidate is `amount` past the reference on one market's rule 4, 5 or 6."""
    if rule == 4:  # magnitude 15 with a shifted centre: the bias moves, the MAE does not
        return cast(world(), candidate={"total_error": amount + 15 * SIGN})
    if rule == 5:  # the champion says 0.5 and so does the candidate, apart from a symmetric wobble
        wobble = np.sqrt(amount) * np.where(DATE % 4 < 2, 1, -1) * np.where(SLOT < 3, 1, -1)
        return cast(world(), candidate={"p_over": 0.5 + wobble})
    if market == "home":  # the line is sharper by exactly `amount` of Brier: shift both its chances
        worse = CALIBRATED + np.where(FAVOURITE, 1, -1) * np.sqrt(amount)
        return cast(world(), candidate={"p_home": worse}, line={"p_home": CALIBRATED})
    base = {"margin": 9.5, "total": 15.0}[market]
    return cast(world(), line={f"{market}_error": (base - amount) * SIGN})


@pytest.mark.parametrize(
    ("market", "rule", "limit"),
    [
        ("home", 6, 0.001),
        ("margin", 6, 0.05),
        ("total", 6, 0.07),
        ("total", 4, 1.5),
        ("total", 5, 0.001),
    ],
)
def test_each_limit_is_where_the_plan_puts_it(market: str, rule: int, limit: float) -> None:
    for factor, passed in ((0.98, True), (1.02, False)):
        forecasts = limit_case(market, rule, factor * limit)
        out = ev.verdict_1(world(), forecasts, "W", kind="main", draws=200)
        entry = out[market]["rules"][rule]
        assert entry["passed"] is passed
        assert entry["limit"] == limit
        assert abs(entry["bias" if rule == 4 else "diff"]) == pytest.approx(factor * limit)


def test_rounding_outside_the_unit_interval_is_read_as_the_bound() -> None:
    games, forecasts = small_case()
    forecasts.loc[0, "p_home"] = 1 + 2e-16
    out = ev.losses(games, forecasts).query("name == 'a' and event_id == '1'")
    assert out["brier"].item() == 0.0


def test_unlisted_group_value_is_still_tested() -> None:
    games = world()
    games.loc[games["phase"] == "late", "phase"] = "cup"
    table = ev.group_table(games, cast(games), "W", "champion", market="margin", draws=200)
    assert list(table.loc[table["group"] == "phase", "value"]) == ["early", "mid", "cup"]


def test_unevaluable_rules_fail_and_missing_games_lower_n() -> None:
    forecasts = cast(world())
    champion_total = (forecasts["name"] == "champion") & (forecasts["event_id"] < "00100")
    forecasts.loc[champion_total, "total_point"] = NAN
    out = check(forecasts, {})
    assert out["total"]["n"] == GAMES - 100 and out["total"]["rules"][6]["n"] == GAMES
    forecasts.loc[forecasts["name"] == "champion", "total_point"] = NAN
    out = ev.verdict_1(world(), forecasts, "W", kind="main", draws=1000)
    assert outcome_map(out)["total"] == [1, 2, 3, 4, 5, 7] and out["total"]["n"] == 0
    assert outcome_map(out)["margin"] == []
    forecasts = cast(world())
    forecasts.loc[forecasts["name"] == "line", "p_home"] = NAN
    out = check(forecasts, {"home": [6]})
    assert out["home"]["rules"][6]["n"] == 0
    assert "| home | all | FAIL |" in ev.verdict_markdown(out)
    with pytest.raises(ValueError, match="no forecaster"):
        ev.verdict_1(world(), forecasts[forecasts["name"] != "line"], "W", kind="main")
    with pytest.raises(ValueError, match="kind"):
        ev.verdict_1(world(), forecasts, "W", kind="Main")


def test_row_order_does_not_matter() -> None:
    games = world()
    forecasts = cast(games, candidate={"margin_error": 9.3 * SIGN + np.linspace(-0.5, 0.5, GAMES)})
    shuffled_games = games.sample(frac=1, random_state=4)
    shuffled = forecasts.sample(frac=1, random_state=5)
    for function in (ev.losses, ev.summary, ev.ladder):
        pd.testing.assert_frame_equal(function(games, forecasts), function(shuffled_games, shuffled))
    first = ev.verdict_1(games, forecasts, "W", kind="main", draws=500)
    second = ev.verdict_1(shuffled_games, shuffled, "W", kind="main", draws=500)
    assert ev.verdict_markdown(first) == ev.verdict_markdown(second)
    assert first["margin"]["rules"][1] == second["margin"]["rules"][1]
    assert ev.verdict_2(games, forecasts, "W", draws=500) == ev.verdict_2(
        shuffled_games, shuffled, "W", draws=500
    )


def test_verdict_2_and_markdown_formats() -> None:
    forecasts = cast(world())
    forecasts.loc[forecasts["name"] == "anchor", "margin_point"] -= 0.5 * SIGN
    out = ev.verdict_2(world(), forecasts, "W", draws=500)
    assert out["margin"]["diff"] == pytest.approx(-0.5) and out["margin"]["clear_better"]
    assert out["total"]["diff"] == 0 and not out["total"]["clear_better"]
    assert ev.verdict_2_adds(out, out) == {"home": False, "margin": True, "total": False}
    frame = pd.DataFrame(
        [
            {"market": "margin", "n": 3, "primary": 9.5, "winner": 0.6667, "brier": NAN},
            {"market": "home", "n": 3, "primary": 0.21, "winner": NAN, "brier": 0.21},
        ]
    )
    text = ev.to_markdown(frame)
    assert "| margin | 3 | 9.500 | 66.7% | - |" in text
    assert "| home | 3 | 0.2100 | - | 0.2100 |" in text


def test_full_size_run_is_fast() -> None:
    rng = np.random.default_rng(8)
    n, dates = 1550, 230
    day = np.sort(rng.integers(0, dates, n))
    games = pd.DataFrame(
        {
            "event_id": np.arange(n).astype(str),
            "date_et": [str(np.datetime64("2025-11-03") + int(d)) for d in day],
            "season": np.where(day < 180, 2026, 2027),
            "phase": rng.choice(["early", "mid", "late", "playoffs"], n),
            "margin": rng.integers(-30, 30, n) + 0.0,
            "total": rng.integers(190, 260, n) + 0.0,
            "x_margin": rng.integers(-14, 14, n) + 0.5,
            "x_total": rng.integers(210, 245, n) + 0.5,
            "x_src_margin": rng.choice(["books", "pm"], n),
            "x_src_total": rng.choice(["books", "pm"], n),
            "b2b_any": rng.integers(0, 2, n) + 0.0,
            "injury_covered": rng.integers(0, 2, n) + 0.0,
        }
    )
    names = ["champion", "anchor", "line", "close", "W1", "W2", "W3", "O1", "O2", "O3", "O4", "x"]
    parts = []
    for name in names:
        values = {c: rng.uniform(0.2, 0.8, n) for c in ev.PROBABILITY_COLUMNS}
        values |= {"margin_point": rng.normal(0, 8, n), "total_point": rng.normal(225, 8, n)}
        parts.append(pd.DataFrame({"event_id": games["event_id"], "name": name} | values))
    forecasts = pd.concat(parts, ignore_index=True)
    start = time.perf_counter()
    ev.summary(games, forecasts)
    ev.ladder(games, forecasts)
    ev.verdict_1(games, forecasts, "W2", kind="main")
    ev.verdict_1(games, forecasts, "O2", kind="own")
    ev.verdict_2(games, forecasts, "W2")
    for name in names[1:]:
        for market in ev.MARKETS:
            ev.group_table(games, forecasts, name, "champion", market=market)
    elapsed = time.perf_counter() - start
    print(f"full size {elapsed:.1f} s")
    assert elapsed < 55
