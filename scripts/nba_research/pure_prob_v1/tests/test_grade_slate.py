"""grade_slate on made-up forecasts, lines and scores only: no real file is read."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.pure_prob_v1 import grade_slate as gs
from scripts.nba_research.pure_prob_v1 import inputs

DAY = "2030-01-05"
TIP = "2030-01-06 00:00:00+00:00"  # cutoff 23:00:00 on the 5th
NOW = pd.Timestamp("2030-01-07T00:00:00Z")
MARGINS = np.arange(-80, 81)
TOTALS = np.arange(90, 421)


def joint(margins: dict[int, float], totals: dict[int, float]) -> np.ndarray:
    pm, pt = np.zeros(len(MARGINS)), np.zeros(len(TOTALS))
    for m, p in margins.items():
        pm[m + 80] = p
    for t, p in totals.items():
        pt[t - 90] = p
    return np.outer(pm, pt)


# Home wins 70%. By 3 exactly 30%, by 10 40%, loses by 4 30%. Total 220 is 20%, 200 35%, 240 45%.
GAME = joint({-4: 0.3, 3: 0.3, 10: 0.4}, {200: 0.35, 220: 0.2, 240: 0.45})


def seal(folder: Path) -> None:
    text = "".join(
        f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}\n" for n in gs.FORECAST_FILES
    )
    (folder / gs.SUMS).write_text(text, encoding="utf-8")


def save(root: Path, games: dict[str, np.ndarray], flags: dict[str, str] | None = None) -> Path:
    folder = gs.forecast_folder(DAY, root)
    folder.mkdir(parents=True)
    rows = [
        {
            "event_id": e,
            "date_et": DAY,
            "tip_utc": TIP,
            "home_id": f"H{e}",
            "away_id": f"A{e}",
            "p_home": float(j.sum(axis=1)[MARGINS > 0].sum()),
            "margin_mean": 4.0,
            "total_mean": 222.0,
            "margin_sd": 6.0,
            "total_sd": 17.0,
            "input_flag": (flags or {}).get(e, ""),
        }
        for e, j in games.items()
    ]
    pd.DataFrame(rows).to_csv(folder / "forecasts.csv", index=False)
    np.savez_compressed(
        folder / "distribution.npz",
        event_id=np.array(list(games)[::-1]),  # another order than the csv: joined by id
        margins=MARGINS,
        totals=TOTALS,
        joint=np.stack(list(games.values())[::-1]),
    )
    (folder / "manifest.json").write_text("{}\n", encoding="utf-8")
    seal(folder)
    return folder


def rung(kind: str, contract: float, p_high: float = 0.5) -> dict[str, Any]:
    return {"type": kind, "contract_line": contract, "p_high": p_high, "slug": f"{kind}{contract}"}


def record(event_id: str, observed: str, *markets: dict[str, Any], start: str = "2030-01-06T00:00Z"):
    return {
        "espn_event_id": event_id,
        "observed_at_utc": observed,
        "event_start_utc": start,
        "markets": list(markets),
        # unlike the forecast's ids, so a pick shows which of the two it was named from
        "home_team": f"Home{event_id}",
        "away_team": f"Away{event_id}",
    }


def run(root: Path, records: list, scores: dict) -> pd.DataFrame:
    gs.lines(DAY, root=root, mids=lambda _: records, now=NOW)
    gs.grade(DAY, root=root, scores=lambda _: scores)
    return pd.read_csv(gs.grade_folder(DAY, root) / "grade.csv", dtype={"event_id": str}).set_index(
        "event_id"
    )


def test_picks_probabilities_and_results(tmp_path: Path) -> None:
    folder = save(tmp_path, {"1": GAME, "2": GAME})
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    records = [
        # contract 5.5 = home -5.5: P(cover) 40%, so the away side at +5.5 with 60%
        record("1", "2030-01-05T22:00:00+00:00", rung("spread", 5.5), rung("total", 210.5)),
        record("2", "2030-01-05T22:00:00+00:00", rung("spread", -1.5), rung("total", 230.0)),
    ]
    out = run(tmp_path, records, {"1": (110, 100), "2": (100, 104)})
    one, two = out.loc["1"], out.loc["2"]
    assert (one.moneyline_pick, one.moneyline_result) == ("Home1", "right")
    assert one.moneyline_p == pytest.approx(0.7)
    assert (one.spread_pick, one.spread_line, one.spread_result) == ("Away1", 5.5, "wrong")
    assert one.spread_p == pytest.approx(0.6)
    assert (one.total_pick, one.total_result) == ("over", "wrong")  # 210 points against 210.5
    assert one.total_p == pytest.approx(0.65)
    assert (two.spread_pick, two.spread_line, two.spread_result) == ("Home2", 1.5, "wrong")
    assert (two.total_pick, two.total_result, two.moneyline_result) == ("under", "right", "wrong")
    assert two.total_p == pytest.approx(0.55)
    assert one.margin_error == pytest.approx(-6.0) and two.total_error == pytest.approx(18.0)
    text = (gs.grade_folder(DAY, tmp_path) / "grade.md").read_text(encoding="utf-8")
    assert "Away1 +5.5: 60.0%, wrong" in text and "moneyline: 1 right, 1 wrong, 0 push, 50.0% right" in text
    assert "total error over 2 games: mean absolute 15.00" in text
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_pushes(tmp_path: Path) -> None:
    save(tmp_path, {"1": GAME})
    records = [record("1", "2030-01-05T22:00:00+00:00", rung("spread", 3.0), rung("total", 220.0))]
    one = run(tmp_path, records, {"1": (112, 109)}).loc["1"]  # margin 3, total 221
    assert (one.spread_pick, one.spread_result) == ("Home1", "push")
    assert one.spread_p == pytest.approx(0.4) and one.spread_push_p == pytest.approx(0.3)
    assert (one.total_pick, one.total_result) == ("over", "right")
    assert one.total_p == pytest.approx(0.45) and one.total_push_p == pytest.approx(0.2)
    assert one.spread_p_no_push == pytest.approx(4 / 7) and one.total_p_no_push == pytest.approx(0.5625)
    text = (gs.grade_folder(DAY, tmp_path) / "grade.md").read_text(encoding="utf-8")
    assert "Home1 -3: 40.0% (push 30.0%; 57.1% without pushes), push" in text
    one = run(tmp_path, records, {"1": (112, 108)}).loc["1"]  # total 220
    assert (one.total_result, one.spread_result) == ("push", "right")


def test_line_is_the_newest_by_time_up_to_the_cutoff(tmp_path: Path) -> None:
    save(tmp_path, {"1": GAME, "2": GAME, "3": GAME})
    records = [
        record("1", "2030-01-05T23:00:00+00:00", rung("spread", 5.5)),  # exactly the cutoff, written first
        record("1", "2030-01-05T21:00:00+00:00", rung("spread", 1.5), rung("total", 210.5)),
        record("1", "2030-01-05T23:00:01+00:00", rung("spread", 9.5), rung("total", 250.5)),
        record("2", "2030-01-05T23:00:01+00:00", rung("spread", 9.5), rung("total", 250.5)),
        # the venue starts 30 minutes before the forecast's tip: its cutoff is 22:30
        record("3", "2030-01-05T22:45:00+00:00", rung("total", 230.5), start="2030-01-05T23:30Z"),
        record(
            "3",
            "2030-01-05T22:15:00+00:00",
            rung("total", 215.5, 0.6),
            rung("total", 219.5, 0.5),
            start="2030-01-05T23:30Z",
        ),
        # a venue start later than the forecast's tip does not move the cutoff later
        record("2", "2030-01-05T23:20:00+00:00", rung("spread", 7.5), start="2030-01-06T01:00Z"),
    ]
    out = run(tmp_path, records, {"1": (110, 100), "2": (110, 100), "3": (110, 100)})
    assert (out.loc["1"].spread_line, out.loc["1"].total_line) == (5.5, 210.5)
    assert (out.loc["2"].spread_pick, out.loc["2"].total_pick) == ("no pick", "no pick")
    assert np.isnan(out.loc["2"].spread_line) and out.loc["2"].moneyline_result == "right"
    assert out.loc["3"].total_line == 219.5 and out.loc["3"].spread_pick == "no pick"
    saved = json.loads((gs.grade_folder(DAY, tmp_path) / "lines.json").read_text(encoding="utf-8"))
    assert saved["games"]["3"]["total"]["mid"] == 0.5
    assert "line missing" in (gs.grade_folder(DAY, tmp_path) / "grade.md").read_text(encoding="utf-8")


def test_a_start_moved_earlier_rules_out_quotes_logged_before_the_move() -> None:
    records = [
        record("1", "2030-01-05T22:55:00+00:00", rung("spread", 9.5)),
        record("1", "2030-01-05T22:58:00+00:00", rung("spread", 7.5), start="2030-01-05T23:30Z"),
        record("1", "2030-01-05T22:20:00+00:00", rung("spread", 5.5)),
    ]
    assert gs.select_lines("1", pd.Timestamp(TIP), records)["spread"]["line"] == -5.5


def test_logged_mids_reads_the_dates_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inputs, "RUNTIME", tmp_path)
    with pytest.raises(SystemExit, match="no line log"):
        gs.logged_mids(DAY)
    path = tmp_path / "research" / "nba_v10_forward" / "pm_mids" / f"{DAY}.jsonl"
    path.parent.mkdir(parents=True)
    first = record("1", "2030-01-05T22:00:00+00:00", rung("spread", 5.5))
    path.write_text(json.dumps(first) + '\n{"half a line', encoding="utf-8")
    assert gs.logged_mids(DAY) == [first]


def test_final_scores_holds_only_completed_games_of_the_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def game(event_id: str, start: str, status: str = "completed") -> dict[str, Any]:
        return {
            "event_id": event_id,
            "event_start_utc": start,
            "status": status,
            "season_type": "regular-season",
            "season_year": 2030,
            "home_team_id": "1",
            "away_team_id": "2",
            "home_team": "Home",
            "away_team": "Away",
            "home_score": 101,
            "away_score": 99,
        }

    rows = [
        game("late", "2030-01-06T03:00:00Z"),  # 22:00 ET on the 5th
        game("live", "2030-01-06T03:00:00Z", "in_progress"),
        game("before", "2030-01-05T03:00:00Z"),  # the 4th in ET
        game("after", "2030-01-07T00:00:00Z"),
    ]
    history = tmp_path / "data" / "historical" / "nba_games_all.jsonl"
    history.parent.mkdir(parents=True)
    history.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(inputs, "DATA", tmp_path / "data")
    for name in ("PLAYER", "BOX_CAPTURES"):
        monkeypatch.setattr(inputs, name, tmp_path / "none")
    monkeypatch.setattr(inputs, "BOX_CACHE", tmp_path / "none.jsonl")
    inputs._research_games.cache_clear()
    try:
        assert gs.final_scores(DAY) == {"late": (101, 99)}
    finally:
        inputs._research_games.cache_clear()  # it holds the made-up (empty) history


def test_unfinished_games_and_flags(tmp_path: Path) -> None:
    save(tmp_path, {"1": GAME, "2": GAME, "3": GAME}, flags={"3": "no injury report"})
    out = run(tmp_path, [], {"2": (0, 0), "3": (90, 100)})
    assert list(out.final) == ["not final", "not final", "100-90"]
    assert out.moneyline_result.isna().tolist() == [True, True, False]
    text = (gs.grade_folder(DAY, tmp_path) / "grade.md").read_text(encoding="utf-8")
    assert "moneyline: 0 right, 1 wrong, 0 push" in text
    assert "## Games without an input flag" in text and "moneyline: 0 right, 0 wrong" in text


def test_a_tie_is_no_pick() -> None:
    assert gs.choose(0.5, 0.0)[0] is None
    assert gs.choose(0.4, 0.2)[0] is None
    assert gs.choose(0.45, 0.2) == (True, 0.45)


def must_not_load(_: str) -> Any:
    raise AssertionError("loaded before the forecast was checked")


@pytest.mark.parametrize("name", gs.FORECAST_FILES)
def test_a_tampered_forecast_is_refused_before_anything_loads(tmp_path: Path, name: str) -> None:
    folder = save(tmp_path, {"1": GAME})
    (folder / name).write_bytes((folder / name).read_bytes() + b" ")
    with pytest.raises(SystemExit, match="does not match"):
        gs.lines(DAY, root=tmp_path, mids=must_not_load, now=NOW)
    with pytest.raises(SystemExit, match="does not match"):
        gs.grade(DAY, root=tmp_path, scores=must_not_load)
    assert not gs.grade_folder(DAY, tmp_path).exists()


def test_refusals(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no saved forecast"):
        gs.lines(DAY, root=tmp_path, mids=must_not_load, now=NOW)
    folder = save(tmp_path, {"1": GAME})
    with pytest.raises(SystemExit, match="too early"):
        gs.lines(DAY, root=tmp_path, mids=must_not_load, now=pd.Timestamp("2030-01-05T23:09:00Z"))
    with pytest.raises(SystemExit, match="run `lines` first"):
        gs.grade(DAY, root=tmp_path, scores=must_not_load)
    gs.lines(DAY, root=tmp_path, mids=lambda _: [], now=NOW)
    # a forecast saved again after the lines were taken, with its own matching sums
    (folder / "manifest.json").write_text(json.dumps({"again": 1}), encoding="utf-8")
    seal(folder)
    with pytest.raises(SystemExit, match="different saved forecast"):
        gs.grade(DAY, root=tmp_path, scores=must_not_load)
    (folder / gs.SUMS).write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="no recorded SHA-256"):
        gs.grade(DAY, root=tmp_path, scores=must_not_load)
