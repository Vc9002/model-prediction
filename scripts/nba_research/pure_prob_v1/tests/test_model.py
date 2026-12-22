"""nba-pure-v1's model half, on a small made-up league (the real rows are not needed)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import builtins
import io
import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, freeze_manifest, inputs
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.model import CANDIDATES, PureModel, Spec, load, system_names
from scripts.nba_research.pure_prob_v1.shape import MARGINS, TOTALS, Shape, fit_shape

FORM = md.FORM_MEASURES
SHAPE = Shape(
    margin_level=2.5,
    margin_slopes=(0.02, 0.0, 0.05, 0.05),
    wide_share=0.1,
    wide_ratio=1.5,
    log_g=(-0.25, -0.1, 0.05, 0.1, 0.15, 0.1, 0.1, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0),
    total_level=2.85,
    total_slopes=(0.1, 0.1, 0.05, 0.05),
    total_shift=-1.0,
    ot_alpha=-1.5,
    ot_beta=-0.18,
    ot_points=25.0,
)


def league(days: int = 60, seed: int = 4, seasons: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for n in range(days):
        season = 2018 + n * seasons // days
        day = date(season - 1, 11, 1) + timedelta(days=n % (days // seasons))
        order = rng.permutation(8)
        for g in range(4):
            home, away = int(order[2 * g]), int(order[2 * g + 1])
            s, u = rng.normal(34, 4, 2), rng.normal(0, 2, 2)
            margin = int(rng.normal(2.5 + s[0] - s[1], 12)) or 3
            total = int(rng.normal(222, 18))
            total += (total - margin) % 2
            row = dict.fromkeys(inputs.ALLOWED, 0.0)
            row |= {
                "event_id": f"{n:03d}{g}",
                "season": season,
                "date_et": day.isoformat(),
                "tip_utc": f"{day.isoformat()}T23:30:00Z",
                "phase": "regular",
                "neutral": False,
                "home_id": str(home),
                "away_id": str(away),
                "home_team": f"T{home}",
                "away_team": f"T{away}",
                "home_score": (total + margin) // 2,
                "away_score": (total - margin) // 2,
                "injury_known": True,
                "report_published_utc": None,
                "eff_base": 111.0,
                "pace_base": 99.0,
                "poss_hat": float(rng.normal(99, 2)),
                "total_const": 0.5,
            }
            for i, side in enumerate(("home", "away")):
                row |= {f"S_{side}": s[i] - 1, f"U_{side}": u[i]}
                row |= {f"S_{side}_exavail": s[i], f"U_{side}_exavail": u[i]}
            rows.append(row)
    return pd.DataFrame(rows)[list(inputs.ALLOWED)]


def form_of(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns of shot_form.build_form."""
    rng = np.random.default_rng(9)
    out = frame[["event_id", "date_et", "season"]].copy()
    for c in md.FORM_ALLOWED[3:]:
        base = 99.0 if "pace" in c else 0.0 if "hca" in c else 111.0
        out[c] = base if "lg" in c else base + rng.normal(0, 2, len(frame))
    return out


def model_of(candidate: str) -> PureModel:
    form = FORM if candidate == "C4" else ()
    starts = {s.name: dict(s.start) for s in (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(FORM))}
    share = (0.6, 0.3) if candidate == "C3" else (1.0, 1.0)
    return PureModel(Spec(candidate, {n: starts[n] for n in system_names(candidate)}, share, form), SHAPE)


HISTORY = league()
LAST_DAY = HISTORY["date_et"].max()
PAST, SLATE = HISTORY[HISTORY["date_et"] < LAST_DAY], HISTORY[HISTORY["date_et"] == LAST_DAY]
FORM_ROWS = form_of(HISTORY)


@pytest.fixture(scope="module", params=CANDIDATES)
def model(request: pytest.FixtureRequest) -> PureModel:
    return model_of(request.param).update(PAST, FORM_ROWS)


def test_table_sums_to_one_without_ties(model: PureModel) -> None:
    forecast = model.forecast(SLATE, FORM_ROWS)
    for i in range(len(SLATE)):
        table = forecast.distribution.table(i)
        assert table.sum() == pytest.approx(1.0, abs=1e-9)
        assert (table >= 0).all()
        assert table[MARGINS == 0].sum() == 0
        odd = (MARGINS[:, None] - TOTALS[None, :]) % 2 == 1
        assert table[odd].sum() == 0
        # The two marginals and the point chance are read off the same table.
        np.testing.assert_allclose(table.sum(axis=1), forecast.distribution.margin_pmf[i], atol=1e-12)
        np.testing.assert_allclose(table.sum(axis=0), forecast.distribution.total_pmf[i], atol=1e-12)
        at = np.unravel_index(table.argmax(), table.shape)
        one = forecast.distribution.take(np.array([i])).log_pmf([MARGINS[at[0]]], [TOTALS[at[1]]])
        assert np.exp(one[0]) == pytest.approx(table[at], rel=1e-9)


def test_p_home_is_the_mass_above_zero(model: PureModel) -> None:
    forecast = model.forecast(SLATE, FORM_ROWS)
    above = forecast.distribution.margin_pmf[:, MARGINS > 0].sum(axis=1)
    np.testing.assert_allclose(forecast.table["p_home"], above, atol=1e-12)
    np.testing.assert_allclose(forecast.distribution.p_cover(0.0).p, above, atol=1e-12)


def test_cover_and_over_are_monotone_and_pushes_are_apart(model: PureModel) -> None:
    d = model.forecast(SLATE, FORM_ROWS).distribution
    cover = np.array([d.p_cover(x).p for x in np.arange(-30, 30.5, 0.5)])
    over = np.array([d.p_over(x).p for x in np.arange(180, 260.5, 0.5)])
    assert (np.diff(cover, axis=0) >= -1e-12).all()  # more points given to the home side
    assert (np.diff(over, axis=0) <= 1e-12).all()  # a higher total to beat
    assert (d.p_cover(-5.5).push == 0).all() and (d.p_over(220.5).push == 0).all()
    np.testing.assert_allclose(d.p_cover(-5).push, d.margin_pmf[:, MARGINS == 5][:, 0])
    np.testing.assert_allclose(d.p_cover(-5).p + d.p_cover(-5).push, d.p_cover(-4.5).p)
    np.testing.assert_allclose(d.p_over(220).p + d.p_over(220).push, d.p_over(219.5).p)


@pytest.mark.parametrize("candidate", CANDIDATES)
def test_walk_uses_no_same_day_or_later_score(candidate: str) -> None:
    cut = sorted(HISTORY["date_et"].unique())[40]
    changed = HISTORY.copy()
    late = changed["date_et"] >= cut
    changed.loc[late, "home_score"] = changed.loc[late, "home_score"].to_numpy() + 40
    changed.loc[late, ["S_home", "S_home_exavail"]] = 34.0  # rows of later games may change too
    changed.loc[changed["date_et"] == cut, ["S_home", "S_home_exavail"]] = HISTORY.loc[
        HISTORY["date_et"] == cut, ["S_home", "S_home_exavail"]
    ]
    frame, before = model_of(candidate).walk(HISTORY, FORM_ROWS)
    _, after = model_of(candidate).walk(changed, FORM_ROWS)
    known = (frame["date_et"] <= cut).to_numpy()
    pd.testing.assert_frame_equal(before.table[known], after.table[known], check_exact=True)
    assert not before.table[~known].equals(after.table[~known])


def test_forecast_after_update_equals_the_walk(model: PureModel) -> None:
    frame, walked = model_of(model.spec.candidate).walk(HISTORY, FORM_ROWS)
    live = model.forecast(SLATE, FORM_ROWS).table
    same = walked.table[(frame["date_et"] == LAST_DAY).to_numpy()].reset_index(drop=True)
    pd.testing.assert_frame_equal(live, same, check_exact=True)


def test_forecast_ignores_the_slates_own_scores_and_refuses_known_days(model: PureModel) -> None:
    blind = SLATE.assign(home_score=np.nan, away_score=np.nan)
    first = model.forecast(blind, FORM_ROWS).table
    pd.testing.assert_frame_equal(first, model.forecast(SLATE, FORM_ROWS).table, check_exact=True)
    with pytest.raises(ValueError, match="too late"):
        model.forecast(PAST.tail(1), FORM_ROWS)


def test_banned_column_raises(model: PureModel) -> None:
    for call in (model.forecast, model.update, model.walk):
        with pytest.raises(ValueError, match="allow-list"):
            call(SLATE.assign(close_margin=3.5), FORM_ROWS)
        for name in ("close_margin", "shots_edge", "adj_line"):
            with pytest.raises(ValueError, match="form columns outside"):
                call(SLATE, FORM_ROWS.assign(**{name: 3.5}))
    with pytest.raises(ValueError, match="form measures outside"):
        PureModel(Spec("C4", {"C4": dict(ce.C2.start)}, form=("close",)), SHAPE).walk(PAST, FORM_ROWS)


def test_a_game_without_form_raises() -> None:
    model = model_of("C4").update(PAST, FORM_ROWS)
    with pytest.raises(ValueError, match="no form row"):
        model.forecast(SLATE, FORM_ROWS.iloc[:-1])
    empty = FORM_ROWS.copy()
    empty.loc[empty.index[-1], "adj_off_home"] = np.nan
    with pytest.raises(ValueError, match="empty form row"):
        model.forecast(SLATE, empty)


def test_a_level_score_is_not_a_result() -> None:
    odd = PAST.copy()
    odd.loc[odd.index[-1], ["home_score", "away_score"]] = 0
    with pytest.raises(ValueError, match="level score"):
        model_of("C1").update(odd)


class _InProcess:
    """Stands in for the process pool, so that patches and the file log reach the fitting code."""

    def __init__(self, _: int) -> None:
        self.map = map

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None


SMALL = league(days=48, seasons=4)
LEAKS = ("none", "row value", "form value", "model code")


@pytest.mark.parametrize("leak", LEAKS)
def test_no_quote_reaches_a_forecast(leak: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit, update and forecast under two sets of quotes. A leak put in on purpose must change the result."""
    quotes = tmp_path / "quotes.json"
    opened: list[str] = []
    real_open, real_io, real_tune, real_derive = builtins.open, io.open, ce.tune, ce.derive

    def logged(opener: Callable) -> Callable:
        def call(file, *args, **kwargs):
            opened.append(str(file))
            return opener(file, *args, **kwargs)

        return call

    def line() -> pd.Series:
        return pd.Series(json.loads(quotes.read_text(encoding="utf-8")))

    def leaky_derive(frame: pd.DataFrame, memory: ce.Memory) -> pd.DataFrame:
        d = real_derive(frame, memory)
        return d.assign(gap=d["gap"] + 0.2 * line().loc[frame["event_id"]].to_numpy())

    monkeypatch.setattr(builtins, "open", logged(real_open))
    monkeypatch.setattr(io, "open", logged(real_io))
    monkeypatch.setattr(fit, "ProcessPoolExecutor", _InProcess)
    monkeypatch.setattr(ce, "tune", lambda *a, **k: real_tune(*a, **(k | {"max_steps": 1})))
    if leak == "model code":
        monkeypatch.setattr(ce, "derive", leaky_derive)
    last = SMALL["date_et"].max()

    def run(seed: int) -> list[np.ndarray]:
        close = np.random.default_rng(seed).normal(0, 6, len(SMALL))
        quotes.write_text(json.dumps(dict(zip(SMALL["event_id"], close, strict=True))), encoding="utf-8")
        monkeypatch.setattr(fit, "CACHE", tmp_path / f"cache{seed}")
        opened.clear()
        frame, form = SMALL.copy(), form_of(SMALL)
        if leak == "row value":
            frame["S_home_exavail"] += 0.2 * line().to_numpy()
        if leak == "form value":
            form["adj_off_home"] += 0.2 * line().to_numpy()
        past, slate = frame[frame["date_et"] < last].reset_index(drop=True), frame[frame["date_et"] == last]
        done, _, _ = fit.fit_targets(past, [2021], ["C4"], form, FORM)
        out = PureModel(done[0]["spec"], done[0]["shape"]).update(past, form).forecast(slate, form)
        d = out.distribution
        return [out.table.drop(columns="event_id").to_numpy(), d.margin_pmf, d.total_pmf, d.table(0)]

    first, second = run(1), run(2)
    same = all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    read_quotes = any(quotes.name in name for name in opened)
    if leak == "none":
        assert same and not read_quotes
    else:
        assert not same and read_quotes


def test_shape_is_recovered_from_its_own_draws() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    centre, spread = rng.normal(2, 6, n), np.zeros(n)
    blowout = rng.random(n) < 0.2
    margin = np.rint(centre + rng.normal(0, 1, n) * np.where(blowout, 20.0, 11.0))
    margin[margin == 0] = 1
    late = rng.random(n) < np.exp(-0.2 * np.abs(margin)) * 0.25
    total = np.rint(220 + rng.normal(0, 17, n) + 23 * late)
    total += (total - margin) % 2
    shape = fit_shape(margin, total, centre, np.full(n, 221.0), spread, spread, np.zeros((n, 4)), [False] * 4)
    assert np.exp(shape.margin_level) == pytest.approx(11.0, abs=1.0)
    assert shape.wide_ratio == pytest.approx(20 / 11, abs=0.4)
    assert shape.wide_share == pytest.approx(0.2, abs=0.12)
    assert np.exp(shape.total_level) == pytest.approx(17.0, abs=1.0)
    assert shape.ot_beta < 0 and 15 < shape.ot_points < 30


def test_save_and_load_give_identical_forecasts(model: PureModel, tmp_path) -> None:
    model.save(tmp_path / "m.json")
    again = load(tmp_path / "m.json")
    one, two = model.forecast(SLATE, FORM_ROWS), again.forecast(SLATE, FORM_ROWS)
    pd.testing.assert_frame_equal(one.table, two.table, check_exact=True)
    np.testing.assert_array_equal(one.distribution.table(0), two.distribution.table(0))
    assert json.loads((tmp_path / "m.json").read_text())["learned"]["through"] == model.through


def test_tuning_never_reads_the_target_season() -> None:
    d = ce.derive(HISTORY, ce.Memory())
    changed = HISTORY.copy()
    changed.loc[changed["season"] == 2019, "home_score"] += 30
    one, two = (
        ce.tune(ce.C1_MARGIN, f.reset_index(drop=True), d, [2018], max_steps=2) for f in (HISTORY, changed)
    )
    assert one == two


def test_swap_strengths_matches_by_event_and_refuses_gaps() -> None:
    refit = HISTORY[["event_id", "S_home"]].assign(S_home=np.arange(len(HISTORY), dtype=float))
    swapped = fit.swap_strengths(HISTORY, refit.sample(frac=1, random_state=1))
    np.testing.assert_array_equal(swapped["S_home"], refit["S_home"])
    with pytest.raises(ValueError, match="no refitted strengths"):
        fit.swap_strengths(HISTORY, refit.iloc[1:])


def test_ties_go_to_the_simpler_candidate() -> None:
    assert fit.pick({"C1": -7.7004, "C2": -7.7000, "C3": -7.7010}) == "C1"
    assert fit.pick({"C1": -7.7010, "C2": -7.7008, "C3": -7.7000}) == "C3"


def test_an_impossible_result_is_not_averaged_away() -> None:
    frame, forecast = model_of("C1").walk(HISTORY)
    g = evaluate.game_rows(frame, forecast.distribution)
    assert np.isfinite(g["log_pmf"]).all()
    g.loc[0, "log_pmf"] = -np.inf
    assert evaluate.measures(g)["log_likelihood"] == float("-inf")


def test_an_impossible_result_sinks_the_difference() -> None:
    n = 40
    g = pd.DataFrame({"event_id": [str(i) for i in range(n)], "date_et": "2024-01-01", "margin": 5.0})
    g = g.assign(total=221.0, p_home=0.6, margin_point=4.0, total_point=220.0, log_pmf=-7.0)
    better = g.assign(log_pmf=np.where(g.index == 0, -np.inf, -6.9))
    out = evaluate.difference(better, g)
    assert out["log_likelihood"]["difference"] == float("-inf")
    assert out["impossible_results"] == {"ours": 1, "other": 0}
    assert evaluate.difference(g.assign(log_pmf=-6.9), g)["log_likelihood"]["difference"] > 0


def test_the_walk_cache_sees_a_change_in_the_derived_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fit, "CACHE", tmp_path)
    monkeypatch.setattr(ce, "tune", lambda system, *_, **__: dict(system.start))
    d = md.with_form(ce.derive(PAST, ce.Memory()), PAST, FORM_ROWS, FORM)
    first = fit._walk_system(("C4", 2019, PAST, d, FORM))[2]["mean"]
    again = fit._walk_system(("C4", 2019, PAST, d, FORM))[2]["mean"]
    assert np.array_equal(first, again, equal_nan=True) and len(list(tmp_path.glob("*.pkl"))) == 1
    moved = fit._walk_system(("C4", 2019, PAST, d.assign(shots_edge=d["shots_edge"] + 5), FORM))[2]["mean"]
    assert not np.array_equal(first, moved, equal_nan=True)


# ---- directions, and what a season may teach itself ------------------------------------------------------


def turned(frame: pd.DataFrame) -> pd.DataFrame:
    """The same games with the two teams' places exchanged."""
    names = {c: c.replace("home", "@").replace("away", "home").replace("@", "away") for c in frame.columns}
    return frame.rename(columns=names)[list(frame.columns)]


def test_swapping_the_teams_flips_all_but_home_advantage(model: PureModel) -> None:
    rows = SLATE.assign(b2b_home=1.0, three_in_four_away=1.0)
    form, turned_form = FORM_ROWS, turned(FORM_ROWS)
    away_from_home = rows.assign(neutral=True)
    here, there = (model.forecast(r, form).table for r in (rows, away_from_home))
    here_turned, there_turned = (model.forecast(turned(r), turned_form).table for r in (rows, away_from_home))
    np.testing.assert_allclose(there["margin_mean"], -there_turned["margin_mean"], atol=1e-6)
    np.testing.assert_allclose(there["total_mean"], there_turned["total_mean"], atol=1e-6)
    np.testing.assert_allclose(there["p_home"], 1 - there_turned["p_home"], atol=1e-9)
    advantage = here["margin_mean"] - there["margin_mean"]
    assert advantage.between(0.5, 6).all()
    np.testing.assert_allclose(advantage, here_turned["margin_mean"] - there_turned["margin_mean"], atol=0.1)


@pytest.mark.parametrize("candidate", CANDIDATES)
@pytest.mark.parametrize("scored", [True, False])
def test_points_scored_and_allowed_push_the_right_way(candidate: str, scored: bool) -> None:
    """Team 0 scores (or allows) 10 more in every past game; its next game must show it."""
    past = PAST.copy()
    for side, other in (("home", "away"), ("away", "home")):
        at = past[f"{side}_id"] == "0"
        gains, meets = (side, other) if scored else (other, side)
        past.loc[at, f"{gains}_score"] += 10
        past.loc[at & (past[f"{gains}_score"] == past[f"{meets}_score"]), f"{gains}_score"] += 1
    before, after = (
        model_of(candidate).update(p, FORM_ROWS).forecast(SLATE, FORM_ROWS).table for p in (PAST, past)
    )
    at_home, away = (SLATE["home_id"] == "0").to_numpy(), (SLATE["away_id"] == "0").to_numpy()
    plays = at_home | away
    margin = (after["margin_mean"] - before["margin_mean"])[plays].iloc[0] * (1 if at_home.any() else -1)
    total = after["total_mean"] - before["total_mean"]
    assert (margin > 0.5) if scored else (margin < -0.5)
    assert total[plays].iloc[0] > total[~plays].mean() + 0.2


def test_c3_blends_with_the_weight_on_c1() -> None:
    def centre(candidate: str) -> np.ndarray:
        return model_of(candidate)._run(PAST.reset_index(drop=True), md._Learned(), None, learn=True)[0].mean

    one, two, three = centre("C1"), centre("C2"), centre("C3")
    assert np.nanmax(np.abs(one - two), axis=0).min() > 0.1  # they differ, so the weights can be seen
    np.testing.assert_allclose(three, one * (0.6, 0.3) + two * (0.4, 0.7), atol=1e-9)
    rng = np.random.default_rng(2)
    one, two = rng.normal(0, 5, (2, 5000, 2))
    y = one * (0.6, 0.3) + two * (0.4, 0.7) + rng.normal(0, 1, (5000, 2))
    parts = {"C1_margin": {"mean": one[:, :1]}, "C1_total": {"mean": one[:, 1:]}, "C2": {"mean": two}}
    assert fit.c1_share(parts, y, np.ones(5000, dtype=bool)) == pytest.approx((0.6, 0.3), abs=0.02)


@pytest.mark.parametrize("candidate", ["C2", "C3"])
def test_the_target_season_does_not_shape_its_own_fit(candidate: str) -> None:
    """Weights, widths and shape for a season must not move when only that season's scores change."""
    rng = np.random.default_rng(6)
    season = np.repeat([2019, 2020, 2021, 2022], 150)
    n = len(season)
    truth = np.column_stack([rng.normal(2, 6, n), rng.normal(222, 5, n)])
    y = np.rint(truth + rng.normal(0, 1, (n, 2)) * (12, 17))
    y[np.isin(y[:, 0], (0, -30)), 0] = 1  # no tie, before or after the shift below
    y[:, 1] += (y[:, 1] - y[:, 0]) % 2

    def part(columns: slice) -> dict[str, Any]:
        mean = truth[:, columns] + rng.normal(0, 3, truth[:, columns].shape)
        return {"settings": {}, "mean": mean, "variance": np.full(mean.shape, 4.0)}

    parts = {"C1_margin": part(slice(0, 1)), "C1_total": part(slice(1, 2)), "C2": part(slice(0, 2))}
    facts, usable = np.zeros((n, len(ce.WIDTH_COLUMNS))), np.ones(n, dtype=bool)

    def fitted(scores: np.ndarray) -> tuple:
        out = fit._finish((candidate, 2022, parts, scores, season, usable, facts, ()))
        return out["spec"].c1_share, out["shape"].to_dict(), out["width_trial"]

    def moved(year: int) -> np.ndarray:
        return y + np.where(season == year, 30, 0)[:, None]

    first = fitted(y)
    assert first == fitted(moved(2022))
    assert first != fitted(moved(2021))


# ---- choosing and freezing -------------------------------------------------------------------------------


def test_nothing_is_frozen_before_all_four_are_scored() -> None:
    choice = {
        "table": dict.fromkeys(CANDIDATES),
        "rows_sha256": fit.rows_digest(HISTORY, FORM_ROWS),
        "code_sha256": fit.code_digest(),
    }
    fit.check_choice(choice, HISTORY, FORM_ROWS)
    with pytest.raises(ValueError, match="C4"):
        fit.check_choice(choice | {"table": dict.fromkeys(CANDIDATES[:3])}, HISTORY, FORM_ROWS)
    with pytest.raises(ValueError, match="choose again"):
        fit.check_choice(choice, HISTORY.assign(S_home=1.0), FORM_ROWS)
    assert "scripts/nba_research/pure_prob_v1/evaluate.py" in choice["code_sha256"]


def test_unusable_games_are_counted_and_refused_in_scored_seasons() -> None:
    usable = np.ones(len(SMALL), dtype=bool)
    usable[:3] = False
    assert fit.season_counts(SMALL, usable)["2018"] == {"games": 48, "unusable": 3}
    broken = SMALL.copy()
    broken.loc[broken.index[-1], "home_score"] = np.nan
    with pytest.raises(ValueError, match="'2021': {'games': 48"):
        fit.fit_targets(broken, [2021], ["C1"])


def test_past_rows_do_not_depend_on_how_far_the_tables_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fit, "CHOOSE_SEASONS", (2018,))
    early = HISTORY["season"] == 2018
    short = fit.rows_digest(*fit.past_rows(HISTORY[early], FORM_ROWS[early.to_numpy()]))
    longer = HISTORY.astype({"home_score": float})
    assert short == fit.rows_digest(*fit.past_rows(longer, FORM_ROWS))
    longer.loc[0, "S_home"] += 0.001
    assert short != fit.rows_digest(*fit.past_rows(longer, FORM_ROWS))


# ---- the one read, on made-up games ----------------------------------------------------------------------


def saved_table(rows: pd.DataFrame) -> pd.DataFrame:
    """A made-up baseline file: `champion` has no joint forecast and lacks five totals."""
    rng = np.random.default_rng(8)
    n = len(rows)
    table = rows[["event_id", "date_et"]].assign(
        tip=rows["tip_utc"],
        margin=rows["home_score"] - rows["away_score"],
        total=rows["home_score"] + rows["away_score"],
        x_margin=rng.integers(-9, 9, n) + 0.5,
        x_total=rng.integers(210, 235, n) + 0.5,
    )
    for name in evaluate.BASELINES:
        table[f"{name}.p_home"] = rng.uniform(0.3, 0.7, n)
        table[f"{name}.margin_point"] = rng.normal(2, 4, n)
        table[f"{name}.total_point"] = rng.normal(222, 4, n)
        table[f"{name}.log_pmf"] = np.nan if name == "champion" else -8.0
        table[f"{name}.p_cover"] = table[f"{name}.p_over"] = 0.5
    table["line.margin_point"], table["line.total_point"] = 2.0, 222.0
    table = table.reset_index(drop=True)
    table.loc[:4, ["champion.total_point", "champion.p_over"]] = np.nan
    return table


class Window:
    """A frozen C1, its manifest and a baseline file, all in one temporary folder."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.rows, self.table = folder, HISTORY.copy(), saved_table(HISTORY.iloc[-40:])
        self.listed = [folder / "frozen.json", folder / "choose.json", folder / "base.csv.gz"]
        self.code = fit.code_digest()

    def seal(self) -> str:
        spec, past = model_of("C1").spec.to_dict(), fit.past_rows(HISTORY, None)
        frozen = {"spec": spec, "shape": SHAPE.to_dict(), "code_sha256": self.code}
        frozen["rows_sha256"] = fit.rows_digest(*past)
        self.listed[0].write_text(json.dumps(frozen), encoding="utf-8")
        self.listed[1].write_text("{}", encoding="utf-8")
        self.table.to_csv(self.listed[2], index=False)
        return freeze_manifest.write(self.listed)


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Window:
    out = Window(tmp_path)
    monkeypatch.setattr(fit, "CHOOSE_SEASONS", (2018,))
    monkeypatch.setattr(fit, "OUT", tmp_path)
    monkeypatch.setattr(fit, "FROZEN", out.listed[0])
    monkeypatch.setattr(fit, "CHOICE", out.listed[1])
    monkeypatch.setattr(fit, "load_rows", lambda _: out.rows.copy())
    monkeypatch.setattr(evaluate, "OUT", tmp_path)
    monkeypatch.setattr(evaluate, "BASELINE", out.listed[2])
    monkeypatch.setattr(evaluate, "BARS", {})
    monkeypatch.setattr(freeze_manifest, "required", lambda: out.listed)
    monkeypatch.setattr(freeze_manifest, "_committed", lambda _: False)
    return out


def test_the_read_runs_once_and_records_its_route(window: Window) -> None:
    sha = window.seal()
    evaluate.read_window(sha)
    route = {"route": "manifest", "manifest_sha256": sha}
    assert json.loads((window.folder / "comparison_started.json").read_text())["approval"] == route
    result = json.loads((window.folder / "comparison.json").read_text())
    assert result["approval"] == route
    side_by_side = result["shared games"]
    assert side_by_side["games"] == 35
    assert {v["games"] for k, v in side_by_side.items() if k != "games"} == {35}
    assert result["every game, nba-pure-v1 alone"]["games"] == 40
    assert result["nba-pure-v1 minus champion"]["total_mae"]["games"] == 35
    assert result["nba-pure-v1 minus champion"]["margin_mae"]["games"] == 40
    assert "log_likelihood" not in result["nba-pure-v1 minus champion"]
    assert result["over Brier (reported, never tuned on)"]["games"] == 35
    assert result["cover Brier (reported, never tuned on)"]["games"] == 40
    with pytest.raises(RuntimeError, match="has been read"):
        evaluate.read_window(sha)


def _wrong_hash(w: Window) -> str:
    w.seal()
    return "0" * 64


def _changed_file(w: Window) -> str:
    sha = w.seal()
    w.listed[1].write_text('{"winner": "C2"}', encoding="utf-8")
    return sha


def _missing_file(w: Window) -> str:
    sha = w.seal()
    w.listed[1].unlink()
    return sha


def _thin_manifest(w: Window) -> str:
    w.seal()
    (w.folder / freeze_manifest.NAME).unlink()
    return freeze_manifest.write(w.listed[:2])


def _not_committed(w: Window) -> str:
    w.seal()
    return freeze_manifest.COMMITTED


def _changed_code(w: Window) -> str:
    w.code = w.code | {"scripts/nba_research/pure_prob_v1/evaluate.py": "0" * 64}
    return w.seal()


def _same_margin_other_scores(w: Window) -> str:
    w.rows.loc[w.rows.index[-1], ["home_score", "away_score"]] += 4
    return w.seal()


def _missing_game(w: Window) -> str:
    w.rows = w.rows.iloc[:-1]
    return w.seal()


def _changed_past(w: Window) -> str:
    w.rows.loc[0, "S_home"] += 0.01
    return w.seal()


def _sealed_day(w: Window) -> str:
    w.table.loc[0, "tip"] = "2026-12-04T00:00:00Z"
    return w.seal()


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        (_wrong_hash, "given hash"),
        (_changed_file, "changed after"),
        (_missing_file, "but missing"),
        (_thin_manifest, "does not list"),
        (_not_committed, "not committed"),
        (_changed_code, "code changed"),
        (_same_margin_other_scores, "1 final scores differ"),
        (_missing_game, "have no row"),
        (_changed_past, "frozen on"),
        (_sealed_day, "sealed days"),
    ],
)
def test_a_failed_check_leaves_the_window_unread(
    window: Window, monkeypatch: pytest.MonkeyPatch, break_it: Callable[[Window], str], message: str
) -> None:
    def never(*_: object) -> None:
        raise AssertionError("a result was computed")

    sha = break_it(window)
    monkeypatch.setattr(evaluate, "game_rows", never)
    monkeypatch.setattr(evaluate, "compare", never)
    with pytest.raises((RuntimeError, ValueError), match=message):
        evaluate.read_window(sha)
    assert not list(window.folder.glob("comparison*"))


def test_the_real_baseline_file_gives_back_its_published_numbers() -> None:
    """Made-up tables cannot show a bar set on the wrong games: that stopped the first read, 2026-12-22."""
    table = pd.read_csv(evaluate.BASELINE, dtype={"event_id": str}, low_memory=False)
    assert len(table) == 1550
    seen = evaluate.check_bars(table)
    assert {name: set(v) for name, v in seen.items()} == {
        name: {measure for measure, *_ in bars} for name, bars in evaluate.BARS.items()
    }
    table.loc[table["line.total_point"].first_valid_index(), "O1.p_home"] = np.nan
    with pytest.raises(ValueError, match="O1 brier"):
        evaluate.check_bars(table)


def test_o1_is_checked_on_games_with_both_lines_and_the_champion_on_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = saved_table(HISTORY.iloc[-40:])
    table.loc[:1, "line.margin_point"] = np.nan
    table.loc[1:3, "line.total_point"] = np.nan
    brier = {n: evaluate.losses(evaluate.baseline_rows(table, n))["brier"] for n in ("O1", "champion")}
    bars = {
        "O1": (("brier", brier["O1"][4:].mean(), 36),),
        "champion": (("brier", brier["champion"].mean(), 40),),
    }
    monkeypatch.setattr(evaluate, "BARS", bars)
    evaluate.check_bars(table)


def test_a_baseline_that_misses_its_published_number_shows_no_figure(
    window: Window, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluate, "BARS", {"O1": (("brier", 0.9, 40),)})
    with pytest.raises(ValueError, match="does not give back") as error:
        evaluate.read_window(window.seal())
    assert not any(ch.isdigit() for ch in str(error.value).replace("O1", ""))
    assert not list(window.folder.glob("comparison*"))


def test_matched_keeps_the_tables_order_and_refuses_doubles() -> None:
    rows, table = HISTORY.reset_index(drop=True), HISTORY.iloc[[7, 2, 30]]
    np.testing.assert_array_equal(evaluate._matched(table, rows), [7, 2, 30])
    for a, b in ((pd.concat([table, table]), rows), (table, pd.concat([rows, rows.iloc[[2]]]))):
        with pytest.raises(ValueError, match="twice"):
            evaluate._matched(a, b)
    with pytest.raises(ValueError, match="have no row"):
        evaluate._matched(table, rows.iloc[:30])


def test_cover_and_over_ask_the_saved_lines_the_right_way() -> None:
    """The saved margin line is the points the home side must win by; compare() turns its sign."""
    frame, forecast = model_of("C1").walk(HISTORY)
    ours, d = evaluate.game_rows(frame, forecast.distribution), forecast.distribution
    out = evaluate.compare(ours, d, saved_table(frame), evaluate.BASELINES)
    x = saved_table(frame)["x_margin"].to_numpy()
    chance = np.array([d.margin_pmf[i, x[i] < MARGINS].sum() for i in range(len(x))])
    hit = ours["margin"].to_numpy() > x
    want = ((chance - hit) ** 2).mean()
    assert out["cover Brier (reported, never tuned on)"]["nba-pure-v1"] == pytest.approx(want, abs=1e-9)
