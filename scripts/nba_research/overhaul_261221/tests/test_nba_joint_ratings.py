"""Own view of `nba-joint-v1`: the filter is the right Gaussian posterior, and nothing stamped on or
after a game's own date can move its forecast. All games here are made up."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.overhaul_261221 import correction as co
from scripts.nba_research.overhaul_261221 import ratings as rt

TEAMS = [str(i) for i in range(1, 9)]
MARGIN = rt.Settings("margin", q_team=0.3, q_home=0.05, rho=0.6, tau_s=3.0, r_line=1.5, r_score=12.0)
TOTAL = rt.Settings(
    "total",
    q_team=0.3,
    q_home=0.0,
    rho=0.6,
    tau_s=3.0,
    r_line=2.0,
    r_score=17.0,
    q_level=0.3,
    tau_level=3.0,
)
SETTINGS = {name: {"margin": MARGIN, "total": TOTAL} for name in rt.OBSERVERS}
PLAN = co.CorrectionPlan({"margin": ("ridge", 10.0), "total": ("boost", 0.0)})
# Everything a game only learns at or after its tip, or that is priced for that game.
LATER_COLUMNS = (
    "margin",
    "total",
    "close_margin",
    "close_total",
    "close_p_home",
    "book_margin",
    "book_total",
    "open_margin",
    "open_total",
    "open_p_home",
    "capture_margin",
    "capture_total",
)


def schedule(seasons: tuple[int, ...] = (2021, 2022, 2023), per_season: int = 60, seed: int = 1):
    """A small league with four games a date, player inputs and noisy lines and scores."""
    rng = np.random.default_rng(seed)
    rows, inputs = [], {}
    for season in seasons:
        day = date(season - 1, 11, 1)
        for n in range(per_season):
            if n % 4 == 0:
                day += timedelta(days=int(rng.integers(1, 4)))
                order = rng.permutation(TEAMS)
            home, away = order[2 * (n % 4)], order[2 * (n % 4) + 1]
            event_id = f"{season}-{n:03d}"
            gap = float(rng.normal(0, 6))
            total = float(rng.normal(222, 5))
            row = {
                "event_id": event_id,
                "season": season,
                "date_et": day.isoformat(),
                "tip_ts": float(day.toordinal() * 86400 + n % 4),
                "phase": "playoffs" if n >= per_season - 8 else "mid",
                "neutral": n % 17 == 0,
                "home_id": home,
                "away_id": away,
                "gap_no_injury": gap,
                "gap_injury_v10": float(rng.normal(0, 1)),
                "gap_injury_c9": float(rng.normal(0, 1)),
                "old_player_margin_no_injury": gap + 2.0,
                "player_total_no_injury": total if season >= 2022 else np.nan,
                "player_total_injury": float(rng.normal(0, 1)) if season >= 2022 else np.nan,
                "old_player_total_no_injury": total - 1.5,
                "b2b_home": float(rng.integers(0, 2)),
                "b2b_away": float(rng.integers(0, 2)),
                "three_in_four_home": float(rng.integers(0, 2)),
                "three_in_four_away": float(rng.integers(0, 2)),
                "altitude": float(n % 11 == 0),
            }
            expected = 2.0 + 0.9 * gap + (int(home) - int(away))
            row["margin"] = expected + rng.normal(0, 12)
            row["total"] = total + rng.normal(0, 17)
            row["close_margin"] = expected + rng.normal(0, 1)
            row["close_total"] = total + rng.normal(0, 2)
            for column in LATER_COLUMNS[4:]:
                row[column] = float(rng.normal(0, 5))
            rows.append(row)
            inputs[event_id] = {
                "pure": {"m_exavail": gap, "x": float(rng.normal()), "market": row["close_margin"]},
                "deep": {"y": float(rng.normal())},
                "tot_pure": {"feats": {"z": float(rng.normal()), "pm_tot_mkt": row["close_total"]}}
                if season >= 2022
                else {},
            }
    return pd.DataFrame(rows), inputs


def alter(games: pd.DataFrame, where: np.ndarray, columns: tuple[str, ...], seed: int = 9) -> pd.DataFrame:
    out = games.copy()
    rng = np.random.default_rng(seed)
    for column in columns:
        out.loc[where, column] = rng.normal(50, 30, int(where.sum()))
    return out


def views(games: pd.DataFrame, inputs: dict) -> dict[str, pd.DataFrame]:
    return co.own_view(games, inputs, SETTINGS, PLAN)


def assert_same(a: dict[str, pd.DataFrame], b: dict[str, pd.DataFrame], ids: pd.Series) -> None:
    for name in a:
        left = a[name].set_index("event_id").loc[ids]
        right = b[name].set_index("event_id").loc[ids]
        for column in left:
            np.testing.assert_array_equal(
                left[column].to_numpy(), right[column].to_numpy(), f"{name} {column}"
            )


@pytest.mark.parametrize("market", rt.MARKETS)
def test_filter_matches_batch_gaussian_posterior(market: str) -> None:
    games, _ = schedule(seasons=(2022, 2023), per_season=16)
    settings = MARGIN if market == "margin" else TOTAL
    data = rt.prepare(games, market)
    run = rt.run_prepared(data, settings, use_lines=True, clip=1e9)

    terms = rt.MARGIN_TERMS if market == "margin" else rt.TOTAL_TERMS
    k = len(terms)
    size = k + rt.LEAGUE_SLOTS
    mean = np.zeros(size)
    mean[:k] = [m for _, m, _ in terms]
    start = np.full(size, settings.tau_s**2)
    start[:k] = [sd**2 for _, _, sd in terms]

    # State at every date as transition and covariance, written out independently of the filter.
    states, previous = [], None
    cov = np.diag(start)
    transition = np.eye(size)
    for day, season, rows in data.dates:
        f, q = np.eye(size), np.zeros(size)
        if previous is not None and season != previous[1]:
            f[k:, k:] *= settings.rho
            q[k:] = settings.tau_s**2
            if market == "total":
                q[0] = settings.tau_level**2
        elif previous is not None:
            q[k:] = settings.q_team**2 * (day - previous[0])
            q[0] = (settings.q_home if market == "margin" else settings.q_level) ** 2 * (day - previous[0])
        previous = (day, season)
        transition = f @ transition
        cov = f @ cov @ f.T + np.diag(q)
        states.append((rows, f, transition.copy(), cov.copy()))

    observations: list[tuple[int, np.ndarray, float, float]] = []  # date number, row vector, noise, value
    for number, (rows, _, _, _) in enumerate(states):
        for i in rows:
            vector = np.zeros(size)
            np.add.at(vector, data.index[i], data.value[i])
            noise = data.extra_sd[i]
            observations.append((number, vector, settings.r_line + noise, data.line[i]))
            observations.append((number, vector, settings.r_score + noise, data.score[i]))

    def cross(a: int, b: int) -> np.ndarray:
        """Cov(state at date a, state at date b)."""
        low, high = sorted((a, b))
        step = np.eye(size)
        for later in range(low + 1, high + 1):
            step = states[later][1] @ step
        forward = step @ states[low][3]
        return forward if a == high else forward.T

    checked = 0
    for number, (rows, _, at_date, state_cov) in enumerate(states):
        past = [o for o in observations if o[0] < number]
        k_yy = np.array([[a @ cross(i, j) @ b for j, b, _, _ in past] for i, a, _, _ in past])
        k_yy = k_yy.reshape(len(past), len(past)) + np.diag([o[2] ** 2 for o in past])
        surprise = np.array([y - v @ states[i][2] @ mean for i, v, _, y in past])
        for i in rows:
            vector = np.zeros(size)
            np.add.at(vector, data.index[i], data.value[i])
            k_fy = np.array([vector @ cross(number, j) @ b for j, b, _, _ in past])
            expected = vector @ at_date @ mean
            variance = vector @ state_cov @ vector
            if past:
                gain = np.linalg.solve(k_yy, k_fy)
                expected += gain @ surprise
                variance -= gain @ k_fy
            assert run.forecast[i] == pytest.approx(expected, abs=1e-7)
            assert run.variance[i] == pytest.approx(variance + data.extra_sd[i] ** 2, abs=1e-7)
            checked += 1
    assert checked == len(games)


def test_margin_row_follows_the_spec_table() -> None:
    games, _ = schedule(seasons=(2022,), per_season=4)
    games["neutral"] = False
    games["phase"] = "playoffs"
    data = rt.prepare(games, "margin")
    row = games.iloc[0]
    expected = [
        1.0,
        row.gap_no_injury,
        row.gap_injury_v10,
        row.gap_injury_c9 - row.gap_injury_v10,
        row.b2b_away - row.b2b_home,
        row.three_in_four_away - row.three_in_four_home,
        row.altitude,
        row.gap_no_injury,
        1.0,
        1.0,
        -1.0,
    ]
    np.testing.assert_allclose(data.value[0], expected)


@pytest.mark.parametrize("columns", [LATER_COLUMNS, ("close_margin", "close_total")])
def test_later_lines_and_scores_leave_forecasts_unchanged(columns: tuple[str, ...]) -> None:
    games, inputs = schedule()
    base = views(games, inputs)
    dates = sorted(games["date_et"].unique())
    for day in (dates[1], dates[len(dates) // 2], dates[-3]):
        changed = alter(games, (games["date_et"] >= day).to_numpy(), columns)
        assert_same(base, views(changed, inputs), games.loc[games["date_et"] <= day, "event_id"])


def test_an_earlier_line_and_score_do_move_the_next_forecast() -> None:
    """Without this the timing tests would pass for a filter that never reads anything."""
    games, inputs = schedule()
    dates = sorted(games["date_et"].unique())
    before, day = dates[20], dates[21]
    base = views(games, inputs)
    on_day = games.loc[games["date_et"] > before, "event_id"]
    for column, moved in (("close_margin", ("O2", "O3")), ("margin", ("O1", "O2"))):
        changed = views(alter(games, (games["date_et"] == before).to_numpy(), (column,)), inputs)
        for name in moved:
            old = base[name].set_index("event_id").loc[on_day, "own_margin"]
            new = changed[name].set_index("event_id").loc[on_day, "own_margin"]
            assert not np.array_equal(old.to_numpy(), new.to_numpy()), f"{name} ignored {column} of {day}"


def test_o1_never_reads_a_line() -> None:
    games, inputs = schedule()
    lines = tuple(c for c in LATER_COLUMNS if c not in ("margin", "total"))
    changed = alter(games, np.ones(len(games), dtype=bool), lines)
    assert_same({"O1": views(games, inputs)["O1"]}, {"O1": views(changed, inputs)["O1"]}, games["event_id"])


def test_appending_later_games_changes_nothing_earlier() -> None:
    games, inputs = schedule()
    cut = sorted(games["date_et"].unique())[-10]
    early = games[games["date_et"] < cut]
    assert_same(views(early, inputs), views(games, inputs), early["event_id"])
    # A team nobody has seen yet must not shift anyone else's numbers either.
    extra = games.tail(1).copy()
    extra[["event_id", "date_et", "home_id"]] = ["new", "2030-01-01", "99"]
    longer = pd.concat([games, extra], ignore_index=True)
    assert_same(views(games, inputs), views(longer, inputs), games["event_id"])


def test_row_order_does_not_matter() -> None:
    games, inputs = schedule()
    shuffled = games.sample(frac=1.0, random_state=3)
    assert_same(views(games, inputs), views(shuffled, inputs), games["event_id"])


def test_missing_gap_gives_nan_and_teaches_nothing() -> None:
    games, inputs = schedule()
    games.loc[70, "gap_no_injury"] = np.nan
    for name, view in views(games, inputs).items():
        assert np.isnan(view.loc[70, "own_margin"]) and np.isnan(view.loc[70, "var_margin"]), name
        assert np.isfinite(view.drop(index=70)["own_margin"]).all(), name
    wild = games.copy()
    wild.loc[70, ["margin", "close_margin"]] = [300.0, 300.0]
    base = rt.run_filter(games, "margin", MARGIN, use_lines=True)
    pd.testing.assert_frame_equal(base, rt.run_filter(wild, "margin", MARGIN, use_lines=True))


def test_gap_before_2019_is_rebuilt_from_the_older_forecast() -> None:
    games, _ = schedule(seasons=(2018,), per_season=4)
    games["gap_no_injury"] = np.nan
    games[["gap_injury_v10", "gap_injury_c9"]] = np.nan
    gap, injury, redistribution = rt.margin_inputs(games)
    row = games.iloc[0]
    rest = 2.36571 * (row.b2b_away - row.b2b_home) + 0.34096 * (
        row.three_in_four_away - row.three_in_four_home
    )
    assert gap[0] == pytest.approx((row.old_player_margin_no_injury - 2.02374 - rest) / 0.91247)
    assert injury[0] == 0 and redistribution[0] == 0


def test_total_fallbacks_use_earlier_dates_only() -> None:
    games, _ = schedule(seasons=(2021, 2022), per_season=8)
    late = games.index[games["season"] == 2022]
    games.loc[late[-1], "player_total_no_injury"] = np.nan
    games.loc[late[-2], ["player_total_no_injury", "old_player_total_no_injury"]] = np.nan
    value, _, extra = rt.total_inputs(games)
    assert games.date_et[late[-1]] == games.date_et[late[-4]]  # one date, so none of it is "earlier"
    earlier = games[games["date_et"] < games.date_et[late[-1]]]
    both = earlier[earlier["season"] == 2022]
    difference = (both.player_total_no_injury - both.old_player_total_no_injury).mean()
    assert value[late[-1]] == pytest.approx(games.old_player_total_no_injury[late[-1]] + difference)
    seen = np.where(
        earlier.season >= 2022, earlier.player_total_no_injury, earlier.old_player_total_no_injury
    )
    assert value[late[-2]] == pytest.approx(seen.mean())
    assert extra[late[-2]] == rt.FALLBACK_NOISE_SD and extra[late[-1]] == 0


def test_recovers_known_team_strengths() -> None:
    rng = np.random.default_rng(4)
    games, _ = schedule(seasons=(2022,), per_season=800)
    strength = dict(zip(TEAMS, np.linspace(-7, 7, len(TEAMS)), strict=True))
    games["gap_no_injury"] = 0.0
    games[["gap_injury_v10", "gap_injury_c9", "b2b_home", "b2b_away"]] = 0.0
    games[["three_in_four_home", "three_in_four_away", "altitude"]] = 0.0
    games["neutral"] = False
    games["phase"] = "mid"
    truth = 2.5 + games.home_id.map(strength) - games.away_id.map(strength)
    games["close_margin"] = truth + rng.normal(0, 1, len(games))
    games["margin"] = truth + rng.normal(0, 12, len(games))
    steady = rt.Settings("margin", q_team=0.02, q_home=0.01, rho=0.7, tau_s=5.0, r_line=1.0, r_score=12.0)
    forecast = rt.run_filter(games, "margin", steady, use_lines=True)["forecast"]
    error = (forecast - truth).iloc[-200:]
    assert np.sqrt((error**2).mean()) < 0.5


def test_correction_ignores_its_own_and_later_seasons() -> None:
    games, inputs = schedule()
    base = rt.run_filter(games, "margin", MARGIN, use_lines=True)
    later = games["season"] >= 2022
    changed = alter(games, later.to_numpy(), LATER_COLUMNS)
    changed_base = base.copy()
    changed_base.loc[later.to_numpy(), "forecast"] += 40
    changed_inputs = dict(inputs)
    for event_id in games.loc[later, "event_id"]:
        changed_inputs[event_id] = {"pure": {"x": 1e3, "new_field": 5.0}, "deep": {}, "tot_pure": {}}
    for kind in ("ridge", "boost"):
        args = {"before_season": 2022, "kind": kind, "strength": 10.0}
        one = co.fit_correction(games, inputs, base, "margin", **args)
        two = co.fit_correction(changed, changed_inputs, changed_base, "margin", **args)
        assert one.names == two.names and "pure.market" not in one.names
        probe = games[games["season"] == 2023]
        np.testing.assert_array_equal(
            co.apply_correction(one, probe, inputs, base), co.apply_correction(two, probe, inputs, base)
        )


def test_market_fields_are_never_features() -> None:
    games, inputs = schedule()
    for market in rt.MARKETS:
        names = co.feature_table(inputs, games["event_id"], market).columns
        assert not {name.split(".")[1] for name in names} & co.MARKET_FIELDS


def test_first_season_has_no_correction_and_freeze_holds() -> None:
    games, inputs = schedule(seasons=(2019, 2020, 2021))
    seen = views(games, inputs)
    first = games["season"] == 2019
    np.testing.assert_array_equal(seen["O3"].loc[first, "own_margin"], seen["O2"].loc[first, "own_margin"])
    assert not np.array_equal(seen["O3"].loc[~first, "own_margin"], seen["O2"].loc[~first, "own_margin"])

    freeze = games.loc[games["season"] == 2020, "date_et"].iloc[20]
    plan = co.CorrectionPlan(PLAN.choice, freeze_from=freeze)
    frozen = co.own_view(games, inputs, SETTINGS, plan)
    changed = alter(games, (games["date_et"] >= freeze).to_numpy(), LATER_COLUMNS)
    after = co.own_view(changed, inputs, SETTINGS, plan)
    # The model itself cannot have moved: the same O2 gives the same correction after the freeze.
    for market in rt.MARKETS:
        rows = games["date_et"] >= freeze
        one = frozen["O3"].loc[rows, f"own_{market}"] - frozen["O2"].loc[rows, f"own_{market}"]
        two = after["O3"].loc[rows, f"own_{market}"] - after["O2"].loc[rows, f"own_{market}"]
        np.testing.assert_allclose(one, two, atol=1e-9)


def test_rounding_noise_in_training_cannot_blow_up_later_games() -> None:
    games, inputs = schedule()
    base = rt.run_filter(games, "margin", MARGIN, use_lines=True)
    noise = np.random.default_rng(2)
    for event_id, season in zip(games["event_id"], games["season"], strict=True):
        value = 50.0 if season >= 2022 else float(noise.choice([0.0, 3e-14, -3e-14]))
        inputs[event_id]["pure"]["replacement"] = value
    fitted = co.fit_correction(games, inputs, base, "margin", before_season=2022, kind="ridge", strength=10.0)
    probe = games[games["season"] == 2023]
    moved = (
        co.apply_correction(fitted, probe, inputs, base)
        - base.set_index("event_id").loc[probe["event_id"], "forecast"]
    )
    assert "pure.replacement" not in fitted.names
    assert np.abs(moved).max() < 30
