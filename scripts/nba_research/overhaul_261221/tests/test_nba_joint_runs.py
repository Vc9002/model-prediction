"""Part F regression and sealed-window guards."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.nba_research.overhaul_261221 import assemble as a
from scripts.nba_research.overhaul_261221 import data
from scripts.nba_research.overhaul_261221 import run_choose as rc
from scripts.nba_research.overhaul_261221 import run_final as rf
from scripts.nba_research.overhaul_261221.common import heavy_slot
from scripts.nba_research.overhaul_261221.fit_shape import load_shapes
from scripts.nba_research.overhaul_261221.lines import scoring_lines


def test_assembly() -> None:
    games = pd.DataFrame(
        {"event_id": list("abcd"), "season": 2021, "margin": [1, 2, 3, 4], "total": [201, 202, 203, 204]}
    )
    pm = {
        "a": {"ml": [[0, 0.6, 1]], "total": [[220, 0.48, 0]]},
        "b": {"ml": [[0, 0.55, 0]]},
        "c": {"total": [[212, 0.46, 3]]},
    }
    own = games[["event_id"]].assign(own_margin=[1.0, 2.0, 3.0, 4.0], own_total=215.0).iloc[::-1]
    s = scoring_lines(games, pm)
    weights = {"margin": 0.0, "total": 0.0}
    fixed = {2021: a.Frozen("2021", {"W2": load_shapes("W2")["2021"]}, {"O2": (4.0, 3.0)}, {"O2": weights})}

    def call(g: pd.DataFrame, blend: bool) -> pd.DataFrame:
        return a.main_forecast("main", fixed, "W2", g, pm, s, own, blend=blend, allow_opener=False)

    base = call(games, False)
    pd.testing.assert_frame_equal(base, call(games, True))
    assert base.centre_src_margin.tolist() == ["pm_ml", "pm_ml", "own", "own"]
    assert base.centre_src_total.tolist() == ["pm", "own", "pm", "own"]
    other = a.own_forecast("O2", fixed, "W2", games, s, own)
    pd.testing.assert_series_equal(base.iloc[-1].drop("name"), other.iloc[-1].drop("name"))
    assert base.p_home.iloc[0] == pytest.approx(0.6, abs=1e-6)
    weights.update(margin=0.2, total=0.3)
    blended = call(games, True)
    assert blended.margin_point.iloc[0] == pytest.approx(0.8 * base.margin_point.iloc[0] + 0.2, abs=1e-5)
    changed = call(games.assign(margin=-games.margin, total=games.total + 2), True)
    assert (blended.log_pmf != changed.log_pmf).all()
    pd.testing.assert_frame_equal(blended.drop(columns="log_pmf"), changed.drop(columns="log_pmf"))
    assert call(games.drop(columns=["margin", "total"]), True).log_pmf.isna().all()


def test_parameters() -> None:
    assert a.blend_weight([2, 3, np.nan], [1, 1, 0], [4, 5, 200]) == pytest.approx(
        (11 / 1255, np.sqrt(12.5 / 1255))
    )
    games = pd.DataFrame(
        {"event_id": list("abc"), "season": [2018, 2020, 2021], "close_margin": 1, "close_total": 210}
    )
    view = games[["event_id"]].assign(own_margin=[10, 3, 100], own_total=[300, 214, 300])
    assert a.own_gap(view, games, 2021) == (2, 4)


def test_reproduction_before_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data, "OUT", tmp_path)
    rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "date_et": date,
                    "margin": 1,
                    "total": 211,
                    "champion.margin_point": 1 - mae,
                    "champion.p_home": 1 - np.sqrt(brier),
                    "champion.total_point": 195.9,
                },
                index=range(n),
            )
            for date, n, mae, brier in [
                ("2025-11-03", 762, 11.019, 0.2159),
                ("2026-02-23", 466, 11.356, 0.1787),
            ]
        ],
        ignore_index=True,
    )
    rows.loc[:2, "champion.total_point"] = np.nan
    assert len(rf.reproduce(rows)) == 5
    rows.loc[0, "champion.margin_point"] = 100
    rows.to_csv(tmp_path / "final_rows.csv.gz", index=False)
    with pytest.raises(ValueError, match="champion reproduction"):
        rf.score(rf.Run())
    assert not (tmp_path / "final.json").exists()


def test_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data, "OUT", tmp_path)
    run = rf.Run()
    with pytest.raises(FileNotFoundError):
        rf.forecast(run)
    run.path("choice.json").write_text(json.dumps(rc.identity()))
    with pytest.raises(FileNotFoundError):
        rf.forecast(run)
    run.path("final_rows.csv.gz").touch()
    with pytest.raises(FileExistsError):
        rf.forecast(run)


def test_rehearsal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def sealed(**kwargs: object) -> None:
        pytest.fail("rehearsal tried to open games directly")

    with heavy_slot("2021 rehearsal"):
        games, inputs = data.load_training()
        games = games[games.season <= 2021]
        monkeypatch.setattr(data, "load_training", lambda: (games, inputs))
        monkeypatch.setattr(data, "load_games", sealed)
        monkeypatch.setattr(data, "SCRATCH", tmp_path)
        run = rf.Run(2021)
        rf.freeze(run)
        path = run.path("frozen_final.json")
        original = path.read_bytes()
        payload = json.loads(original)
        payload["fixed"]["blend_weight"]["O3"]["total"] = 99.0
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match="mismatch"):
            rf.forecast(run)
        path.write_bytes(original)
        counts = rf.forecast(run)
        assert counts["rows"] == (games.season == 2021).sum() > 0
        with pytest.raises(FileExistsError):
            rf.forecast(run)
        monkeypatch.setattr(data, "load_training", sealed)
        report = rf.score(run)
        assert set(report["verdict_1"]) == {"main", "own"}
        assert run.path("final_tables.md").stat().st_size > 100
        assert rc.CAVEATS in run.path("final_tables.md").read_text(encoding="utf8")
        assert json.loads(run.path("final.json").read_text())["reproduction"] == []


def test_mechanical_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rc, "YEARS", (2020, 2021))
    g = pd.DataFrame(
        {
            "season": [2020, 2020, 2021, 2021],
            "date_et": ["2020-01-01", "2020-01-02", "2021-01-01", "2021-01-02"],
            "event_id": list("abcd"),
            "margin": 4,
            "total": 220,
            "b2b_home": 0,
            "b2b_away": 0,
            "book_margin_line": 4.0,
            "book_total_line": 220.0,
            "book_margin_p_low": 0.5,
            "book_total_p_low": 0.5,
            "book_margin_age_min": 1.0,
            "book_total_age_min": 1.0,
            "L_margin": 4.0,
            "L_total": 220.0,
        }
    )
    s = scoring_lines(g, {})
    views = {}
    for k, gap in zip(rc.OWN, [4, 2, 1], strict=True):
        views[k] = g[["event_id"]].assign(own_margin=4.0 - gap, own_total=220.0 + gap)
        views[k].attrs["name"] = k
    shapes = {v: load_shapes(v)["2020"] for v in rc.VERSIONS}
    fixed = a.Frozen(
        "2020", shapes, dict.fromkeys(rc.OWN, (2.0, 3.0)), {k: {"margin": 0.0, "total": 0.0} for k in rc.OWN}
    )
    result = rc.decide(
        rc.scored(g, s), views, dict.fromkeys(rc.VERSIONS, dict.fromkeys(rc.YEARS, fixed)), {}, s
    )
    assert result["distance"]["path"] == list(rc.OWN)
    assert result["choice"]["own"] == "O3"
    assert not result["choice"]["blend"]
    assert not result["o4_trigger"]
    assert json.loads(rc.encode(result))["verdict_2"]["home"]["n"] == 4


@pytest.mark.parametrize(
    "quotes",
    [
        {},
        {"a": {"ml": []}},
        {"a": {"decision_utc": "2025-11-03T01:00:00+00:00", "ml": [[0, 0.55, 1]]}},
        {"a": {"date_et": "2021-02-01", "total": [[220, 0.5, 1]]}},
    ],
)
def test_quotes_before_reservation(quotes: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def sealed(**kwargs: object) -> None:
        pytest.fail("opened final window before checking quotes")

    monkeypatch.setattr(data, "OUT", tmp_path)
    monkeypatch.setattr(data, "load_games", sealed)
    monkeypatch.setattr(data, "load_polymarket_quotes", lambda: quotes)
    run = rf.Run()
    choice = {**rc.identity(), "shape": "W2"}
    run.path("choice.json").write_text(json.dumps(choice))
    fixed = a.Frozen("final", {"W2": load_shapes("W2")["2021"]}, {"O1": (2.0, 3.0)}, {})
    payload = {"choice": choice, "fixed": rf.asdict(fixed)}
    payload["sha256"] = rf.digest(payload)
    run.path("frozen_final.json").write_text(rc.encode(payload))
    with pytest.raises(ValueError, match="Polymarket"):
        rf.forecast(run, "synthetic guard check")
    assert not run.path("final_rows.csv.gz").exists()
    rf.check_quotes({"a": {"decision_utc": "2025-11-03T05:00:00+00:00", "ml": [[0, 0.55, 1]]}})


def test_total_only_preserves_fair_line() -> None:
    g = pd.DataFrame({"event_id": ["a", "b"], "season": 2021})
    pm = {key: {"total": [[220.5, 0.5, 0]]} for key in g.event_id}
    own = g[["event_id"]].assign(own_margin=[18.0, np.nan], own_total=230.0)
    fixed = a.Frozen("2021", {"W2": load_shapes("W2")["2021"]}, {"O1": (3.0, 4.0)}, {})
    out = a.main_forecast(
        "main", {2021: fixed}, "W2", g, pm, scoring_lines(g, pm), own, blend=False, allow_opener=False
    )
    assert out.loc[0, "centre_src_margin"] == "own"
    assert out.loc[0, "centre_src_total"] == "pm"
    assert out.loc[0, "total_point"] == pytest.approx(220.5, abs=1e-6)
    assert out.loc[0, "p_over"] == pytest.approx(0.5, abs=1e-6)
    assert np.isnan(out.loc[1, "p_over"])


def test_pooled_tables_keep_openers_separate() -> None:
    g = pd.DataFrame(
        {
            "event_id": list("abcd"),
            "season": 2021,
            "date_et": "2021-01-01",
            "phase": "mid",
            "margin": 3,
            "total": 221,
            "x_margin": 2.5,
            "x_total": 220.5,
            "b2b_any": 0,
            "injury_covered": 1,
            "x_src_margin": "books",
            "x_src_total": ["books", "opener", "books", "books"],
        }
    )
    row = g[["event_id"]].assign(
        p_home=0.6,
        margin_point=2.0,
        total_point=222.0,
        p_cover=0.5,
        p_over=0.5,
        centre_src_margin=["books", "books", "opener", "own"],
        centre_src_total="books",
    )
    f = pd.concat([row.assign(name=name) for name in ("W1", "champion", "line")], ignore_index=True)
    tables = rc.tables(g, f, in_sample=True)
    assert tables["Agreement"].n.eq(1).all()
    for title in ("Summary", "Paired differences", "Ladder"):
        frame = tables[title]
        for group in ("all", "month", "season_part"):
            if title == "Ladder" and group == "month":
                continue
            assert frame.loc[frame.group == group, "n"].max() == 1
        for group in ("source_margin", "source_total", "season_sources", "season_centres"):
            assert frame.loc[frame.group == group, "value"].str.contains("opener").any()
    summary = tables["Summary"]
    home = summary[(summary.name == "W1") & (summary.market == "home")]
    assert home.loc[home.group == "source_margin", "n"].sum() == 4
