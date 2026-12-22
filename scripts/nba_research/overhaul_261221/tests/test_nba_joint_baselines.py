"""Baselines against the champions' own serving functions. Forecasts against forecasts and lines only."""

from __future__ import annotations

import copy
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import POSTSEASON_TYPES
from model_prediction.models import nba_ml_v13, nba_spread_v13, nba_total_v14
from model_prediction.nba_v10_forward import anchor_mean
from scripts.nba_research.overhaul_261221 import baselines
from scripts.nba_research.overhaul_261221.data import REPO, load_polymarket_quotes, load_training
from scripts.nba_research.overhaul_261221.lines import scoring_lines

SAMPLE = 300


@pytest.fixture(scope="module")
def world():
    games, inputs = load_training()
    scoring = scoring_lines(games, load_polymarket_quotes())
    have = games["event_id"].map(lambda e: e in inputs).to_numpy()
    rng = np.random.default_rng(261221)
    picked = np.sort(rng.choice(np.flatnonzero(have), SAMPLE, replace=False))
    sample, lines = games.iloc[picked], scoring.iloc[picked]
    return {
        "games": games,
        "inputs": inputs,
        "scoring": scoring,
        "sample": sample,
        "lines": lines,
        "champion": baselines.champion_forecasts(sample, inputs, lines),
        "own": baselines.champion_forecasts(sample, inputs, lines, total_centre="own"),
        "champions": baselines.load_champions(),
    }


def _rows(world, frame):
    return zip(
        world["sample"].to_dict("records"),
        world["lines"].to_dict("records"),
        frame.to_dict("records"),
        strict=True,
    )


def _same(ours: float, theirs: float) -> None:
    assert ours == pytest.approx(theirs, abs=1e-9)


def test_frame_is_one_row_per_game(world):
    for name in ("champion", "own"):
        frame = world[name]
        assert list(frame.columns) == baselines.COLUMNS
        assert list(frame["event_id"]) == list(world["sample"]["event_id"])
        assert frame["log_pmf"].isna().all()
    assert set(world["champion"]["name"]) == {"champion"}
    assert set(world["own"]["name"]) == {"champion_own_centre"}


def test_moneyline_and_spread_equal_the_serving_functions(world):
    ml, _ = nba_ml_v13.load_v13_artifacts(REPO)
    _, spread = nba_spread_v13.load_spread_v13_artifacts(REPO)
    covered = 0
    for game, line, row in _rows(world, world["champion"]):
        pure = world["inputs"][game["event_id"]]["pure"]
        _same(row["p_home"], nba_ml_v13.score_v13_ml_home(ml, pure))
        if not math.isfinite(line["x_margin"]):
            continue
        for column, step in baselines.MARGIN_STEPS.items():
            scored = nba_spread_v13.score_spread_v13_home(
                spread,
                pure,
                line["x_margin"] + step,
                is_playoff=game["season_type"] in POSTSEASON_TYPES,
            )
            _same(row[column], scored["p_home"])
            _same(row["margin_point"], scored["p_blend_margin"])
        covered += 1
    assert covered > SAMPLE * 0.9


def _price(champions, line: float, centre: float, p_cls: float, drift: float) -> float:
    return nba_total_v14.price_v14_total_decision(
        contract_line=line,
        anchor_line=centre,
        anchor_source="polymarket_mid",
        sigma=18.27,
        logit_weight=0.2,
        live_override_drift=champions.live_override_drift,
        fallback_override_drift=champions.fallback_override_drift,
        p_cls_over=p_cls,
        pm_drift=drift,
        model_mean=0.0,
    )["p_over"]


def test_total_equals_the_serving_pricing(world):
    champions = world["champions"]
    assert (champions.total_sigma, champions.logit_weight) == (18.27, 0.2)
    own_rows = served_rows = 0
    for (game, line, row), own in zip(
        _rows(world, world["champion"]), world["own"].to_dict("records"), strict=True
    ):
        tot = world["inputs"][game["event_id"]]["tot_pure"]
        if not tot:
            assert math.isnan(row["total_point"]) and math.isnan(row["p_over"])
            continue
        mean = (
            0.20 * tot["iso90_avail"]
            + 0.35 * tot["iso180_avail"]
            + 0.30 * tot["v10_avail"]
            + 0.15 * tot["v9_1_hl_blend"]
        )
        _same(row["total_point"], mean)
        _same(own["total_point"], mean)
        _same(row["total_point"], game["champion_total_mean"])
        for column, step in baselines.TOTAL_STEPS.items():
            x = line["x_total"] + step
            if not math.isfinite(x):
                assert math.isnan(row[column]) and math.isnan(own[column])
                continue
            diffs = {k: tot[v] - x for k, v in baselines.LINE_DIFFS.items()}
            p_cls = nba_total_v14.score_v14_cls_over(champions.total_engine, tot["feats"], diffs)
            _same(own[column], 0.8 * (1.0 - NormalDist().cdf((x - mean) / 18.27)) + 0.2 * p_cls)
            _same(own[column], _price(champions, x, mean, p_cls, 0.0))
            own_rows += 1
            if line["x_src_total"] not in ("books", "pm"):
                assert math.isnan(row[column])
                continue
            centre = anchor_mean(line["x_total"], 1.0 - line["p_total"], 18.27)
            expected = _price(champions, x, centre, p_cls, 0.0)
            _same(row[column], expected)
            served_rows += 1
            # The function replaces the number once the late price move is large; we never pass one.
            moved = _price(champions, x, centre, p_cls, 0.45)
            _same(moved, 0.95)
            assert moved != pytest.approx(expected, abs=1e-3)
    assert own_rows and served_rows


def test_total_stand_ins(world):
    inputs, champions = world["inputs"], world["champions"]
    games = world["games"]
    stamped = world["scoring"].query("x_src_total in ('books', 'pm')")["event_id"]
    event_id = next(e for e in stamped if e in inputs and inputs[e]["tot_pure"])
    one = games[games["event_id"] == event_id]
    lines = world["scoring"][world["scoring"]["event_id"] == event_id].assign(x_total=225.5)

    broken = copy.deepcopy(inputs[event_id])
    del broken["tot_pure"]["feats"]["p_repl_c9"]
    row = baselines.champion_forecasts(one, {event_id: broken}, lines).iloc[0]
    own = baselines.champion_forecasts(one, {event_id: broken}, lines, total_centre="own").iloc[0]
    blend = broken["tot_pure"]["v9_1_hl_blend"]
    _same(row["total_point"], blend)
    p_cls = 1.0 - NormalDist().cdf((225.5 - blend) / 18.27)
    _same(own["p_over"], _price(champions, 225.5, blend, p_cls, 0.0))
    centre = anchor_mean(225.5, 1.0 - lines["p_total"].iat[0], 18.27)
    _same(row["p_over"], _price(champions, 225.5, centre, p_cls, 0.0))

    nothing = baselines.champion_forecasts(one, {}, lines).iloc[0]
    assert nothing[baselines.COLUMNS[2:]].isna().all()


def test_missing_line_leaves_point_forecasts(world):
    sample = world["sample"].iloc[:20]
    lines = world["lines"].iloc[:20].assign(x_margin=np.nan, x_total=np.nan)
    frame = baselines.champion_forecasts(sample, world["inputs"], lines)
    reference = world["champion"].iloc[:20]
    chances = list(baselines.MARGIN_STEPS) + list(baselines.TOTAL_STEPS)
    assert frame[chances].isna().all().all()
    for column in ("p_home", "margin_point", "total_point"):
        pd.testing.assert_series_equal(frame[column], reference[column], check_index=False)


def test_orientation(world):
    frame = world["champion"]
    for columns in (list(baselines.MARGIN_STEPS), list(baselines.TOTAL_STEPS)):
        ladder = frame[columns].dropna().to_numpy()
        assert len(ladder) > 50
        assert (np.diff(ladder, axis=1) <= 1e-12).all()
        assert (ladder[:, 0] > ladder[:, -1]).all()
    sample = world["sample"]
    assert np.corrcoef(frame["margin_point"], sample["close_margin"])[0, 1] > 0.85
    assert ((frame["p_home"] > 0.5) == (frame["margin_point"] > 0)).mean() > 0.9
    edge = frame["margin_point"].to_numpy() - world["lines"]["x_margin"].to_numpy()
    have = np.isfinite(edge)
    assert np.corrcoef(edge[have], frame["p_cover"].to_numpy()[have])[0, 1] > 0.7


def test_anchor_line_and_close(world):
    games, scoring = world["games"], world["scoring"]
    anchor = baselines.anchor_forecasts(scoring)
    line = baselines.line_forecasts(scoring)
    close = baselines.close_forecasts(games, scoring)
    for frame in (anchor, line, close):
        assert list(frame.columns) == baselines.COLUMNS
        assert list(frame["event_id"]) == list(games["event_id"])

    books = scoring["x_src_margin"].isin(["books", "pm"]).to_numpy()
    k = int(np.flatnonzero(books & np.isfinite(scoring["p_margin"].to_numpy()))[-1])
    x, p = scoring["x_margin"].iat[k], scoring["p_margin"].iat[k]
    centre = anchor_mean(x, 1.0 - p, 13.792)
    _same(anchor["margin_point"].iat[k], centre)
    _same(anchor["p_cover"].iat[k], p)
    _same(anchor["p_m_p4"].iat[k], NormalDist(centre, 13.792).cdf(2 * centre - (x + 4.0)))
    _same(anchor["p_home"].iat[k], NormalDist().cdf(centre / 12.48))
    _same(line["margin_point"].iat[k], x)
    _same(line["p_cover"].iat[k], p)
    _same(close["margin_point"].iat[k], games["close_margin"].iat[k])
    _same(
        close["p_cover"].iat[k],
        NormalDist().cdf((games["close_margin"].iat[k] - x) / 13.792),
    )
    opener = (scoring["x_src_margin"] == "opener").to_numpy()
    assert opener.any()
    assert line.loc[opener, ["margin_point", "p_cover"]].isna().all().all()
    assert line[["p_m_p4", "p_t_p6"]].isna().all().all()
