"""Idea 6: which time is decided, what the filter learns from, and that off is v1."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import evaluate, fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.tests.test_model import form_of, league
from scripts.nba_research.pure_prob_v2 import common, compare, garbage

HISTORY = league(days=200, seasons=4)  # 2018 warms up, 2019-2020 before the target 2021
TARGET = 2021
FORM = form_of(HISTORY)
NINE = garbage.CUT


@pytest.fixture(autouse=True)
def _enough_memory() -> None:
    common.guard()


# ---- one game --------------------------------------------------------------------------------------------


def _play(period: int, clock: str, home: int, away: int) -> dict[str, Any]:
    return {
        "period": {"number": period},
        "clock": {"displayValue": clock},
        "homeScore": home,
        "awayScore": away,
    }


def _game(*fourth: tuple[str, int, int], start: tuple[int, int] = (90, 70)) -> list[dict[str, Any]]:
    """Three quarters ending at `start`, then the 4th-quarter plays given as (clock, home, away)."""
    return [_play(3, "0.0", *start), *(_play(4, *p) for p in fourth)]


def _split(plays: list[dict[str, Any]]) -> garbage.Split:
    last = plays[-1]
    reason, split = garbage.split_plays(plays, last["homeScore"], last["awayScore"])
    assert reason == garbage.USED and split is not None
    return split


@pytest.mark.parametrize(
    "text, tenths", [("12:00", 7200), ("9:01", 5410), ("9:00", 5400), ("29.1", 291), ("0.0", 0)]
)
def test_both_clock_formats(text: str, tenths: int) -> None:
    assert garbage.clock_tenths(text) == tenths


def test_a_lead_of_20_from_nine_minutes_is_decided_to_the_end() -> None:
    split = _split(_game(("0.0", 100, 80)))
    assert (split.decided, split.length) == (NINE, garbage.REGULATION)
    # the points of a play after 9:00 with the lead held are decided
    assert (split.home, split.away, split.home_decided, split.away_decided) == (90, 70, 10, 10)
    split = _split(_game(("0.0", 100, 84), start=(90, 70)))
    assert (split.home, split.away, split.home_decided, split.away_decided) == (90, 70, 10, 14)


def test_the_worked_example_of_the_rules() -> None:
    split = _split(_game(("0.0", 90, 70)))
    home, away = split.reading(0.0)
    assert home - away == pytest.approx(20 * 48 / 39)
    assert split.reading(1.0) == (90.0, 70.0)
    half_home, half_away = split.reading(0.5)
    assert half_home - half_away == pytest.approx(20 * 2880 / 2610)


def test_the_nine_minute_line() -> None:
    before = _split(_game(("9:01", 93, 70), ("0.0", 93, 70)))
    assert (before.home, before.home_decided, before.decided) == (93, 0, NINE)
    on = _split(_game(("9:00", 93, 70), ("0.0", 93, 70)))
    assert (on.home, on.home_decided, on.decided) == (90, 3, NINE)


def test_the_lead_line() -> None:
    assert _split(_game(("0.0", 89, 70), start=(89, 70))).decided == 0
    assert _split(_game(("0.0", 90, 70))).decided == NINE


def test_a_third_quarter_blowout_that_closes_is_not_decided() -> None:
    plays = [_play(3, "5:00", 80, 40), _play(3, "0.0", 80, 65), _play(4, "0.0", 101, 99)]
    assert _split(plays).decided == 0


def test_minutes_count_again_once_the_lead_is_under_20() -> None:
    split = _split(_game(("6:00", 90, 71), ("3:00", 92, 71), ("0.0", 92, 71)))
    # decided 9:00-6:00 (lead 20) and 3:00-0:00 (lead 21), not 6:00-3:00 (lead 19)
    assert split.decided == 3600
    # the basket that cut the lead was scored while it was 20; the one that restored it was not
    assert (split.home_decided, split.away_decided) == (0, 1)


def test_overtime_is_never_decided() -> None:
    plays = [_play(3, "0.0", 90, 70), _play(4, "0.0", 100, 100), _play(5, "1:00", 130, 100)]
    split = _split(plays)
    assert split.length == garbage.REGULATION + garbage.OVERTIME
    assert split.decided == NINE  # the 4th quarter only
    assert split.home_decided == 10 and split.away_decided == 30


def test_a_late_logged_play_does_not_run_the_clock_back() -> None:
    split = _split(_game(("1:00", 90, 70), ("2:00", 92, 70), ("0.0", 92, 70)))
    assert split.decided == NINE


@pytest.mark.parametrize(
    "plays, final, reason",
    [
        # a score taken back for good: the highest seen is then not the final one
        (
            [_play(3, "0.0", 90, 70), _play(4, "0.0", 89, 80)],
            (89, 80),
            "highest score is not the final score",
        ),
        ([_play(3, "0.0", 90, 70)], (90, 70), "no 4th quarter"),
        (_game(("0.0", 100, 80)), (101, 80), "highest score is not the final score"),
    ],
)
def test_bad_plays_keep_the_full_score(plays, final, reason) -> None:
    assert garbage.split_plays(plays, *final) == (reason, None)


def test_a_row_logged_with_an_earlier_score_changes_nothing() -> None:
    clean = _game(("6:00", 92, 70), ("3:00", 92, 73), ("0.0", 95, 73))
    stale = _game(("6:00", 92, 70), ("6:00", 90, 70), ("3:00", 92, 73), ("3:00", 92, 70), ("0.0", 95, 73))
    assert _split(stale) == _split(clean)


class _Only(Mapping):
    """A mapping that fails the test when a field outside its list is read."""

    def __init__(self, data: dict[str, Any], allowed: set[str]) -> None:
        self.data, self.allowed = data, allowed

    def __getitem__(self, key: str) -> Any:
        assert key in self.allowed, f"read {key}"
        value = self.data[key]
        return _Only(value, {"number", "displayValue"}) if isinstance(value, dict) else value

    def __iter__(self):
        raise AssertionError("fields listed")

    def __len__(self) -> int:
        return len(self.data)


def test_only_the_listed_play_fields_are_read() -> None:
    allowed = {"period", "clock", "homeScore", "awayScore"}
    plays = [_Only({**p, "text": "poison", "wallclock": "x"}, allowed) for p in _game(("0.0", 100, 80))]
    assert garbage.split_plays(plays, 100, 80)[0] == garbage.USED


# ---- files -----------------------------------------------------------------------------------------------


@pytest.fixture
def sources(tmp_path, monkeypatch) -> tuple[Path, Path]:
    packed, captures = tmp_path / "plays", tmp_path / "captures"
    packed.mkdir()
    captures.mkdir()
    monkeypatch.setattr(garbage, "PLAYS", packed)
    monkeypatch.setattr(inputs, "BOX_CAPTURES", captures)
    return packed, captures


def test_both_sources_and_their_failures(sources) -> None:
    packed, captures = sources
    plays = _game(("0.0", 100, 80))
    with gzip.open(packed / "1.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"event_id": "1", "plays": plays}, handle)
    (captures / "2.json").write_text(
        json.dumps({"payload": {"plays": plays, "pickcenter": "poison", "odds": "poison"}}), encoding="utf-8"
    )
    (captures / "3.json").write_text(json.dumps({"payload": {"plays": []}}), encoding="utf-8")
    (captures / "4.json").write_text("{half", encoding="utf-8")
    games = [garbage.Game(str(n), 2020, 100, 80) for n in range(1, 6)]
    splits, counts = garbage.read_all(games)
    assert set(splits) == {"1", "2"} and splits["1"] == splits["2"]
    assert counts == {
        2020: {"games": 5, "plays": 2, "with decided time": 2, "no plays": 1, "unreadable": 1, "no file": 1}
    }


def test_only_games_of_the_fold_seasons_are_opened(monkeypatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(garbage, "plays_of", lambda e: (opened.append(e), ("no file", []))[1])
    monkeypatch.setattr(fit, "CHOOSE_SEASONS", (2019, 2020))
    garbage.read_all(garbage.games_of(HISTORY))
    assert opened == HISTORY.loc[HISTORY["season"] <= 2020, "event_id"].tolist()


def test_thin_coverage_stops_the_run(monkeypatch) -> None:
    monkeypatch.setattr(fit, "CHOOSE_SEASONS", (2019,))
    good = {"games": 100, "plays": 85}
    garbage.require_coverage({2018: good, 2019: good})
    for counts in ({2018: good, 2019: {"games": 100, "plays": 84}}, {2018: good}):
        with pytest.raises(SystemExit, match="2019"):
            garbage.require_coverage(counts)


# ---- the filter and folds --------------------------------------------------------------------------------


def _locked(candidate: str = "C4") -> common.Locked:
    columns = md.FORM_MEASURES if candidate == "C4" else ()
    systems = (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(md.FORM_MEASURES))
    settings = {TARGET: {s.name: dict(s.start) for s in systems}}
    d = common.derived(HISTORY, FORM if columns else None, columns)
    return common.Locked(candidate, HISTORY, d, columns, settings, pd.DataFrame())


def _splits(rows: pd.DataFrame, seed: int = 1) -> dict[str, garbage.Split]:
    """Made-up decided time that moves every game's reading."""
    rng = np.random.default_rng(seed)
    out = {}
    for event_id, home, away in zip(rows["event_id"], rows["home_score"], rows["away_score"], strict=True):
        a, b = (int(x) for x in rng.integers(0, 30, 2))
        out[event_id] = garbage.Split(int(home) - a, int(away) - b, a, b, NINE, garbage.REGULATION)
    return out


def _walk(locked: common.Locked, splits: dict[str, garbage.Split], weight: float) -> dict[str, Any]:
    settings = locked.settings[TARGET]["C4"]
    return garbage.walk("C4", settings, locked.frame, locked.d, locked.columns, splits, weight)


def test_without_decided_games_the_walk_is_v1s_to_the_bit() -> None:
    locked = _locked()
    ours = _walk(locked, {}, 0.5)  # our own call of the filter, not the bypass
    theirs = common.walk("C4", locked.settings[TARGET]["C4"], locked.frame, locked.d, locked.columns)
    for name in ("mean", "variance"):
        assert np.array_equal(ours[name], theirs[name], equal_nan=True)


def test_a_games_plays_move_later_forecasts_only() -> None:
    locked = _locked()
    at = 400
    event_id, day = HISTORY["event_id"].iloc[at], HISTORY["date_et"].iloc[at]
    base = _walk(locked, {}, 0.0)["mean"]
    moved = _walk(locked, {event_id: garbage.Split(40, 40, 40, 0, NINE, garbage.REGULATION)}, 0.0)["mean"]
    until = (HISTORY["date_et"] <= day).to_numpy()
    assert np.array_equal(base[until], moved[until], equal_nan=True)
    assert not np.array_equal(base[~until], moved[~until], equal_nan=True)


def test_the_readings_change_but_the_frame_keeps_final_scores() -> None:
    frame = HISTORY.head(3)
    before = frame.copy()
    event_id = frame["event_id"].iloc[1]
    split = garbage.Split(80, 70, 20, 10, NINE, garbage.REGULATION)
    y = garbage.learning_scores(ce.C2, frame, {event_id: split}, 0.0)
    final = ce.score_matrix(ce.C2, frame)
    assert y[1].tolist() == pytest.approx([10 * 48 / 39, 150 * 48 / 39])
    assert np.array_equal(y[[0, 2]], final[[0, 2]])
    pd.testing.assert_frame_equal(frame, before)


def _choose(splits: dict[str, garbage.Split], locked: common.Locked) -> float:
    settings = locked.settings[TARGET]["C4"]
    return garbage.choose_weight("C4", settings, locked.frame, locked.d, TARGET, locked.columns, splits)


def test_no_decided_games_chooses_off() -> None:
    assert _choose({}, _locked()) == 1.0


def test_the_choice_does_not_see_the_target_season() -> None:
    locked = _locked()
    splits = _splits(HISTORY[HISTORY["season"] < TARGET])
    later = _splits(HISTORY[HISTORY["season"] >= TARGET], seed=7)
    assert _choose(splits, locked) == _choose(splits | later, locked)


def test_the_choice_takes_a_weight_that_forecasts_final_scores_better() -> None:
    """Final scores are team strength plus noise piled into decided time, so leaving it out must help."""
    rng = np.random.default_rng(3)
    frame = HISTORY.copy()
    strength = rng.normal(0, 8, 8)
    splits = {}
    for row, (home, away) in enumerate(zip(frame["home_id"], frame["away_id"], strict=True)):
        true = strength[int(home)] - strength[int(away)]
        noise = rng.normal(0, 30)
        points = 111 + round(true / 2), 111 - round(true / 2)
        garbage_points = 40 + round(noise / 2), 40 - round(noise / 2)
        frame.loc[frame.index[row], ["home_score", "away_score"]] = [
            round(points[0] * 0.8125) + garbage_points[0] // 2,
            round(points[1] * 0.8125) + garbage_points[1] // 2,
        ]
        splits[frame["event_id"].iloc[row]] = garbage.Split(
            round(points[0] * 0.8125),
            round(points[1] * 0.8125),
            garbage_points[0] // 2,
            garbage_points[1] // 2,
            NINE,
            garbage.REGULATION,
        )
    locked = _locked()
    locked.frame = frame
    assert _choose(splits, locked) < 1.0


def _v1_rows(locked: common.Locked) -> pd.DataFrame:
    """The fold as `fit.fit_targets` builds it."""
    keep = (locked.frame["season"] <= TARGET).to_numpy()
    frame, d = locked.frame[keep], locked.d[keep]
    parts = {
        n: common.walk(n, locked.settings[TARGET][n], frame, d, locked.columns)
        for n in md.system_names(locked.candidate)
    }
    out = fit._finish(common.fold_job(locked.candidate, TARGET, parts, frame, d, locked.columns))
    facts = d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float)
    return common.game_rows(frame, out, facts, TARGET)


def test_off_is_v1_and_reads_no_plays(monkeypatch) -> None:
    monkeypatch.setattr(garbage, "read_all", lambda games: pytest.fail("off read the plays"))
    locked = _locked()
    rows, chosen = garbage.LockedFold()(locked, TARGET, True)
    pd.testing.assert_frame_equal(rows, _v1_rows(locked))
    assert chosen == {"C4": {"weight": 1.0}}


def test_rows_are_graded_on_final_scores(monkeypatch) -> None:
    splits = _splits(HISTORY)
    counts = {s: {"games": 1, "plays": 1} for s in (2018, 2019, 2020, 2021)}
    monkeypatch.setattr(garbage, "read_all", lambda games: (splits, counts))
    monkeypatch.setattr(garbage, "require_coverage", lambda counts: None)
    monkeypatch.setattr(garbage, "choose_weight", lambda *a: 0.0)
    locked = _locked()
    rows, chosen = garbage.LockedFold()(locked, TARGET, False)
    v1 = _v1_rows(locked)
    for name in ("event_id", "margin", "total"):
        pd.testing.assert_series_equal(rows[name], v1[name])
    assert not np.allclose(rows["margin_point"], v1["margin_point"])
    assert chosen["C4"] == {"weight": 0.0} and set(chosen["plays"]) == {"2018", "2019", "2020", "2021"}


# ---- the verdict -----------------------------------------------------------------------------------------


def _rows(shift: float) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    out = []
    for season, games in compare.GAMES_PER_SEASON.items():
        margin, total = rng.integers(1, 20, games), rng.integers(190, 250, games)
        out.append(
            pd.DataFrame(
                {
                    "event_id": [f"{season}{i:05d}" for i in range(games)],
                    "date_et": [f"{season - 1}-11-{1 + i % 28:02d}" for i in range(games)],
                    "season": season,
                    "log_pmf": rng.normal(-8, 1, games),
                    "margin_point": margin + rng.normal(0, 12, games),
                    "total_point": total + rng.normal(0, 18, games),
                    "p_home": rng.uniform(0.2, 0.8, games),
                    "margin": margin,
                    "total": total,
                }
            )
        )
    rows = pd.concat(out, ignore_index=True)
    rows["log_pmf"] += shift * np.random.default_rng(6).uniform(0, 1, len(rows))
    return rows


def test_the_verdict_is_compares_own_with_margin_mae_as_the_extra_bar() -> None:
    v1, new = _rows(0.0), _rows(0.01)
    ours, theirs = garbage.verdict(new, v1), compare.compare(new, v1, 2)  # same totals: idea 2's bar passes
    shared = {k: v for k, v in ours["checks"].items() if k != "extra_bar"}
    assert shared == {k: v for k, v in theirs["checks"].items() if k != "extra_bar"}
    assert ours["difference"] == theirs["difference"]
    assert ours["verdict"] == "PASS (candidate only)"
    gain = ours["difference"]["log_likelihood"]
    assert garbage.wide_interval(new, v1, 0.95) == pytest.approx((gain["low"], gain["high"]))
    wide = ours["log_likelihood_gain_99"]
    assert wide["low"] < gain["low"] < gain["high"] < wide["high"]
    worse = new.assign(
        margin_point=new["margin_point"] + np.sign(new["margin_point"] - new["margin"]) * 0.005
    )
    out = garbage.verdict(worse, v1)
    assert out["checks"]["margin_mae_not_worse"] and not out["checks"]["extra_bar"]
    assert evaluate.DRAWS == 4000


# ---- the run ---------------------------------------------------------------------------------------------


def _made_up_run(tmp_path, monkeypatch, run_idea) -> tuple[Path, Path, Path]:
    v1, cache, out = tmp_path / "v1", tmp_path / "cache", tmp_path / "out"
    (v1 / "captures").mkdir(parents=True)
    (v1 / "shot_capture_cache.jsonl").write_text("", encoding="utf-8")
    for name, value in {
        "CACHE": v1 / "shot_capture_cache.jsonl",
        "SETTINGS": v1 / "shot_settings.json",
        "CAPTURES": v1 / "captures",
    }.items():
        monkeypatch.setattr(shot_form, name, value)
    monkeypatch.setattr(player_refit, "CACHE_DIR", v1 / "player_refit")
    monkeypatch.setattr(garbage, "CACHE_DIR", cache)
    monkeypatch.setattr(common, "OUT", out)
    monkeypatch.setattr(common, "guard", lambda: None)
    monkeypatch.setattr(common, "be_polite", lambda: None)
    if run_idea:
        monkeypatch.setattr(common, "run_idea", run_idea)
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    return v1, cache, out


def test_the_run_refuses_any_write_outside_its_folders(tmp_path, monkeypatch) -> None:
    def run_idea(number: int, fold: object) -> None:
        assert number == 6
        (tmp_path / "v1" / "stray.txt").write_text("x", encoding="utf-8")

    v1, _, _ = _made_up_run(tmp_path, monkeypatch, run_idea)
    with pytest.raises(PermissionError, match="stray"):
        garbage.main(["--run"])
    assert not (v1 / "stray.txt").exists()


def test_a_second_run_is_refused(tmp_path, monkeypatch) -> None:
    _, _, out = _made_up_run(tmp_path, monkeypatch, None)
    out.mkdir()
    (out / "rows_idea6.csv.gz").write_bytes(b"first")
    monkeypatch.setattr(common, "load_locked", lambda: pytest.fail("got past the refusal"))
    with pytest.raises(SystemExit, match="one run"):
        garbage.main(["--run"])
    assert (out / "rows_idea6.csv.gz").read_bytes() == b"first"
