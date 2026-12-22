"""Idea 2: what is cut back to regulation, what stays final, and that off and no-overtime are v1."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import pytest

from model_prediction.features.nba_player_ratings import N_STATS, STAT_KEYS, GameBox, PlayerLine
from scripts.nba_research.pure_prob_v1 import centres as ce
from scripts.nba_research.pure_prob_v1 import fit, inputs, player_refit, shot_form
from scripts.nba_research.pure_prob_v1 import model as md
from scripts.nba_research.pure_prob_v1.shape import ScoreDistribution, fit_shape
from scripts.nba_research.pure_prob_v1.tests.test_model import form_of, league
from scripts.nba_research.pure_prob_v2 import common, regulation

HISTORY = league(days=200, seasons=4)  # 2018 warms up, 2019-2020 before the target 2021
TARGET = 2021
FORM = form_of(HISTORY)


@pytest.fixture(autouse=True)
def _enough_memory() -> None:
    common.guard()


# ---- one game --------------------------------------------------------------------------------------------


def _game(home: int = 120, away: int = 114, minutes: float = 265.0) -> GameBox:
    stats = tuple(10.0 if k in ("fga", "tov") else 0.0 for k in STAT_KEYS)
    assert len(stats) == N_STATS
    players = tuple(PlayerLine(f"p{i}", f"P {i}", i < 8, minutes / 8, i % 8 < 5, stats) for i in range(16))
    return GameBox(
        "1", "2024-01-02", "2024-01-03T00:00Z", 2024, "regular-season", "2", "1", "H", "A",
        home, away, players,
    )  # fmt: skip


@pytest.mark.parametrize("minutes", [238.0, 240.0, 243.0])
def test_a_game_without_overtime_is_returned_as_it_is(minutes: float) -> None:
    game = _game(minutes=minutes)
    assert regulation.regulate(game, None) is game
    assert regulation.regulate(game, ([30, 30, 30, 30], [29, 28, 29, 28])) is game


def test_overtime_is_cut_by_linescore() -> None:
    game = _game(home=125, away=120, minutes=290.0)
    out = regulation.regulate(game, ([25, 25, 25, 25, 10, 15], [25, 25, 25, 25, 10, 10]))
    assert (out.home_score, out.away_score, out.overtimes) == (100, 100, 2)
    assert out.possessions() == pytest.approx(game.possessions() * 48 / 58)
    assert out.players is game.players
    assert repr(out) != repr(game)  # v1's cache keys hash repr


def test_the_linescore_beats_wrong_minutes() -> None:
    game = _game(home=120, away=100, minutes=274.0)
    assert regulation.minute_overtimes(game) == 1
    assert regulation.regulate(game, ([30] * 4, [25] * 4)) is game


@pytest.mark.parametrize(
    "lines",
    [
        None,
        ([30, 30, 30, 30, 9], [28, 29, 29, 28, 5]),  # does not add up to the final
        ([31, 30, 30, 30, 4], [28, 29, 29, 28, 5]),  # longer than four periods but not level after four
        ([60, 65], [60, 59]),  # not periods
    ],
)
def test_without_a_usable_linescore_the_minutes_decide(lines: regulation.Lines | None) -> None:
    out = regulation.regulate(_game(home=125, away=119, minutes=265.0), lines)
    assert out.overtimes == 1
    assert out.home_score == out.away_score == pytest.approx(122 * 48 / 53)


# ---- linescores ------------------------------------------------------------------------------------------


def test_team_box_gives_points_by_period_and_nothing_else(tmp_path) -> None:
    rows = [
        {"event_id": e, "home_away": w, "linescores": [str(p)] * 4, "spread": "poison", "score": 999}
        for e, p in (("1", 30), ("2", 40))
        for w in ("home", "away")
    ]
    path = tmp_path / "team_box.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert regulation.team_box_lines(path, {"1"}) == {"1": ([30.0] * 4, [30.0] * 4)}


def test_a_capture_gives_points_by_period_and_nothing_else(tmp_path) -> None:
    def side(where: str, points: int) -> dict:
        return {"homeAway": where, "score": "999", "linescores": [{"displayValue": str(points)}] * 4}

    path = tmp_path / "1.json"
    header = {"competitions": [{"odds": "poison", "competitors": [side("away", 20), side("home", 30)]}]}
    path.write_text(
        json.dumps({"event_id": "1", "payload": {"header": header, "pickcenter": "poison"}}),
        encoding="utf-8",
    )
    assert regulation.capture_lines(path) == ([30.0] * 4, [20.0] * 4)
    assert regulation.capture_lines(tmp_path / "none.json") is None


real = pytest.mark.skipif(
    not inputs.BOX_CACHE.exists() or not regulation.TEAM_BOX.exists(), reason="untracked data not present"
)


@real
def test_every_real_overtime_has_a_linescore_that_checks_out() -> None:
    games = inputs.load_games(regulation.THROUGH)
    found = regulation.counts(games, regulation.load_linescores(games))
    assert set(found) == {str(y) for y in range(2017, 2026)}
    for season in found.values():
        assert season["ot"] == season["ot_checked"] > 0
        assert season["fallback"] == season["rejected"] == 0  # no game's overtime is unknown


@real
def test_ratings_change_only_after_an_overtime_game_and_never_backwards(tmp_path) -> None:
    games = inputs.load_games("2017-12-31")
    lines = regulation.load_linescores(games)
    # The warm-up season is left as v1 has it, so the first change is the first overtime of 2017-18.
    cut = [g if g.season_year < 2018 else regulation.regulate(g, lines.get(g.event_id)) for g in games]
    first = min(g.date for g in cut if isinstance(g, regulation.RegulationGame) and g.season_year == 2018)
    fits = player_refit.fit_season(games, 2018, tmp_path)

    def walk(which: list[GameBox]) -> pd.DataFrame:
        rows = player_refit.walk_seasons(which, {2018}, fits, None)
        return pd.DataFrame(rows).set_index("event_id")

    v1, ours = walk(games), walk(cut)
    day = pd.Series({g.event_id: g.date for g in games}).loc[v1.index]
    early = (day <= first).to_numpy()
    assert early.any() and not early.all()
    pd.testing.assert_frame_equal(ours[early], v1[early], check_exact=True)
    assert not np.allclose(ours.loc[~early, "pace_base"], v1.loc[~early, "pace_base"])
    short = walk([g for g in cut if g.date <= first])
    pd.testing.assert_frame_equal(short, ours.loc[short.index], check_exact=True)


def test_row_checks_count_changes(monkeypatch) -> None:
    v1 = HISTORY.head(40).reset_index(drop=True)
    ids = v1["event_id"].astype(str)
    learning = v1.copy()
    learning.loc[[3, 7], ["home_score", "away_score"]] = 100.0
    chosen = pd.DataFrame({"event_id": ids, "season": v1["season"]})
    found = regulation.check_rows(v1, v1.copy(), learning, v1[["season"]], chosen, set(ids.iloc[[3]]))
    assert found["ids_match_choose_rows"] and found["ids_match_v1_in_order"]
    assert found["no_overtime_rows_with_changed_scores"] == 1  # row 7 was changed without an overtime
    assert found["overtime_rows_not_level"] == found["duplicate_ids"] == found["missing_ids"] == 0
    assert found["rows_differing_outside_player_columns"] == found["not_finite"]["final_new_cells"] == 0


# ---- rows and folds --------------------------------------------------------------------------------------


def test_only_overtime_games_change_in_the_learning_rows() -> None:
    frame = HISTORY.head(4)
    event_id = frame["event_id"].iloc[1]
    values = {**vars(_game()), "event_id": event_id, "home_score": 101, "away_score": 101}
    out = regulation.learning_frame(frame, [regulation.RegulationGame(**values, overtimes=1)])
    assert out.loc[out["event_id"] == event_id, ["home_score", "away_score"]].to_numpy().tolist() == [
        [101, 101]
    ]
    rest = frame["event_id"] != event_id
    pd.testing.assert_frame_equal(out[rest], frame[rest], check_dtype=False)
    pd.testing.assert_frame_equal(
        out.drop(columns=["home_score", "away_score"]), frame.drop(columns=["home_score", "away_score"])
    )


def _locked(candidate: str) -> common.Locked:
    columns = md.FORM_MEASURES if candidate == "C4" else ()
    systems = (ce.C1_MARGIN, ce.C1_TOTAL, ce.C2, ce.with_form(md.FORM_MEASURES))
    settings = {TARGET: {s.name: dict(s.start) for s in systems}}
    d = common.derived(HISTORY, FORM if columns else None, columns)
    return common.Locked(candidate, HISTORY, d, columns, settings, pd.DataFrame())


def _v1_rows(locked: common.Locked) -> pd.DataFrame:
    """The fold as `fit.fit_targets` builds it."""
    keep = (HISTORY["season"] <= TARGET).to_numpy()
    d = locked.d[keep]
    parts = {
        n: common.walk(n, locked.settings[TARGET][n], HISTORY[keep], d, locked.columns)
        for n in md.system_names(locked.candidate)
    }
    done = fit._finish(common.fold_job(locked.candidate, TARGET, parts, HISTORY[keep], d, locked.columns))
    return common.game_rows(HISTORY[keep], done, d[list(ce.WIDTH_COLUMNS)].to_numpy(dtype=float), TARGET)


@pytest.mark.parametrize("candidate", ["C1", "C2", "C3", "C4"])
def test_fold_off_and_no_overtime_are_v1(candidate: str, monkeypatch) -> None:
    locked = _locked(candidate)
    monkeypatch.setattr(regulation, "_PREPARED", {})
    # Out of order, so the form has to be matched to the rows by game.
    monkeypatch.setattr(fit, "load_form", lambda through, columns: FORM.iloc[::-1] if columns else None)
    monkeypatch.setattr(regulation, "regulation_rows", lambda frame: (frame, frame.copy()))
    v1 = _v1_rows(locked)
    for off in (True, False):
        pd.testing.assert_frame_equal(regulation.fold(locked, TARGET, off)[0], v1, check_exact=True)


def test_filters_learn_from_regulation_but_games_are_graded_on_finals(monkeypatch) -> None:
    locked = _locked("C2")
    lower = HISTORY.copy()
    some = lower.index[::5]
    lower.loc[some, ["home_score", "away_score"]] -= 10
    monkeypatch.setattr(regulation, "_PREPARED", {})
    monkeypatch.setattr(regulation, "regulation_rows", lambda frame: (frame, lower))
    on, off = (regulation.fold(locked, TARGET, o)[0] for o in (False, True))
    pd.testing.assert_frame_equal(on[["event_id", "margin", "total"]], off[["event_id", "margin", "total"]])
    assert not np.allclose(on["total_point"], off["total_point"])
    # Lower learned totals are made up by the shape fitted on finals, not left as a bias.
    assert abs((on["total_point"] - off["total_point"]).mean()) < 1.5


def test_overtime_is_added_once() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    late = rng.random(n) < 0.06
    margin = np.rint(rng.normal(0, np.where(late, 6, 13)))
    margin[margin == 0] = 1
    total = np.rint(rng.normal(220, 15, n) + 22 * late)
    total += (total - margin) % 2
    centre, flat = np.full(n, 220.0), np.zeros(n)
    facts = np.zeros((n, len(ce.WIDTH_COLUMNS)))
    shape = fit_shape(margin, total, flat, centre, flat, flat, facts, [False] * facts.shape[1])
    mean, _ = ScoreDistribution(shape, flat, centre, flat, flat, facts).total_moments()
    # Centres are regulation centres: the forecast lands on the final mean, not 1.3 above or below it.
    # How the 1.3 splits between the shift and the overtime part is not identified, so only the sum is held.
    # (The parity line above also adds about 0.5 to each total, which the shift absorbs.)
    assert mean.mean() == pytest.approx(total.mean(), abs=0.4)


def test_rows_are_built_from_regulated_games_in_the_v2_cache(monkeypatch) -> None:
    walked, source = [object()], [object()]
    seen: dict[str, object] = {}

    def build_refit(through: str, **kwargs: object) -> str:
        seen.update(kwargs, through=through)
        return "refit"

    def swap(frame: pd.DataFrame, refit: str) -> pd.DataFrame:
        seen.update(kept=frame["season"].tolist(), refit=refit)
        return frame

    monkeypatch.setattr(inputs, "load_games", lambda through: walked)
    monkeypatch.setattr(regulation, "load_box_games", lambda box, end_date: source)
    monkeypatch.setattr(regulation, "load_linescores", lambda games: "lines")
    monkeypatch.setattr(regulation, "regulate_all", lambda games, lines: ["regulated", games, lines])
    monkeypatch.setattr(regulation, "learning_frame", lambda final, games: games)
    monkeypatch.setattr(inputs, "injury_reports", lambda: "reports")
    monkeypatch.setattr(player_refit, "build_refit", build_refit)
    monkeypatch.setattr(fit, "swap_strengths", swap)
    frame = pd.DataFrame({"season": [regulation.LAST_SEASON, regulation.LAST_SEASON + 1]})
    _, learning = regulation.regulation_rows(frame)
    assert seen["through"] == regulation.THROUGH == "2025-06-30"
    assert seen["games"] == learning == ["regulated", walked, "lines"]
    assert seen["fit_source"] == ["regulated", source, "lines"]
    # The refit cache is per version of this file: v1's own key does not see it.
    code = hashlib.sha256(Path(regulation.__file__).read_bytes()).hexdigest()[:12]
    assert seen["cache_dir"] == regulation.CACHE_DIR / f"refit_{code}"
    assert regulation.CACHE_DIR.parts[-2:] == ("nba_pure_v2", "regulation_refit")
    assert seen["injuries"] == "reports" and seen["workers"] == 1
    assert seen["kept"] == [regulation.LAST_SEASON] and seen["refit"] == "refit"


class _InProcess:
    def __init__(self, **_kwargs: object) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def map(self, fn, items, chunksize: int = 1):
        return map(fn, items)


def _made_up_run(tmp_path, monkeypatch, run_idea):
    """``main --run`` on made-up v1 folders; returns (v1 folder, our cache, our outputs)."""
    v1, cache, out = tmp_path / "v1", tmp_path / "cache", tmp_path / "out"
    for folder in (v1 / "captures", v1 / "fetched"):
        folder.mkdir(parents=True)
    (v1 / "shot_capture_cache.jsonl").write_text("", encoding="utf-8")
    for name, value in {
        "OUT": v1,
        "CACHE": v1 / "shot_capture_cache.jsonl",
        "SETTINGS": v1 / "shot_settings.json",
        "CAPTURES": v1 / "captures",
        "FETCHED": v1 / "fetched",
        "ProcessPoolExecutor": _InProcess,
        "parse_capture": lambda path: {"event_id": path.stem},
    }.items():
        monkeypatch.setattr(shot_form, name, value)
    monkeypatch.setattr(player_refit, "CACHE_DIR", v1 / "player_refit")
    monkeypatch.setattr(regulation, "CACHE_DIR", cache)
    monkeypatch.setattr(common, "OUT", out)
    monkeypatch.setattr(common, "guard", lambda: None)
    monkeypatch.setattr(common, "be_polite", lambda: None)
    monkeypatch.setattr(common, "run_idea", run_idea)
    monkeypatch.setattr("sys.argv", ["regulation", "--run"])
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    return v1, cache, out


def test_a_new_capture_during_the_run_is_redirected_and_does_not_stop_it(tmp_path, monkeypatch) -> None:
    games: list[str] = []

    def run_idea(number: int, fold: object) -> None:
        games.extend(shot_form.load_captures())  # v1 appends what it parses to its cache
        inputs._write_atomic(tmp_path / "v1" / "live.pkl", b"x")
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "rows.csv").write_text("x", encoding="utf-8")

    v1, cache, out = _made_up_run(tmp_path, monkeypatch, run_idea)
    (v1 / "captures" / "401.json").write_text("{}", encoding="utf-8")  # newer than v1's cache
    regulation.main()
    assert games == ["401"] and (out / "rows.csv").exists()
    assert (v1 / "shot_capture_cache.jsonl").read_text(encoding="utf-8") == ""
    assert "401" in (cache / "v1_copies" / "shot_capture_cache.jsonl").read_text(encoding="utf-8")
    assert not (v1 / "live.pkl").exists()
    assert shot_form.CACHE == v1 / "shot_capture_cache.jsonl"


def test_the_run_refuses_any_other_write(tmp_path, monkeypatch) -> None:
    def run_idea(number: int, fold: object) -> None:
        (tmp_path / "v1" / "stray.txt").write_text("x", encoding="utf-8")

    v1, _, _ = _made_up_run(tmp_path, monkeypatch, run_idea)
    with pytest.raises(PermissionError, match="stray"):
        regulation.main()
    assert not (v1 / "stray.txt").exists()
