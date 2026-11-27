"""quick 261126-uwm T4: first-sighting, fee-netted NCAAB edge-bucket report (pure parts + a ro load)."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from model_prediction.ncaab_first_sighting_report import (
    BBO_PROVENANCE,
    bucket_report,
    cell_stats,
    edge_bucket,
    load_event_context,
    load_rows,
    main,
    render_markdown,
)

SPREAD, TOTAL, ML = "ncaab-spread-v7", "ncaab-total-v6", "ncaab-moneyline-v7m"


def _row(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "pick_id": "p",
        "model_id": SPREAD,
        "market_type": "spread",
        "selection": "home",
        "line": -3.5,
        "edge": 0.06,
        "ask": 0.50,
        "status": "superseded",
        "created_at_utc": "2026-11-22T10:00:00Z",
        "event_id": "E1",
        "provenance": BBO_PROVENANCE,
        "result": None,
        "away_score": None,
        "home_score": None,
    }
    base.update(kw)
    return base


def _settled(**kw: Any) -> dict[str, Any]:
    return _row(status="settled", **kw)


def _fixture() -> list[dict[str, Any]]:
    # E1 final 70-74: home wins by 4, so home -3.5 wins and home -4.5 loses.
    return [
        _row(pick_id="a1"),
        _settled(
            pick_id="a2",
            created_at_utc="2026-11-22T12:00:00Z",
            edge=0.13,
            ask=0.55,
            line=-4.5,
            result="loss",
            away_score="70",
            home_score="74",
        ),
        # Push: away +4 on E1 (margin -4 + 4 = 0).
        _row(pick_id="b1", selection="away", line=4.0, edge=0.10, ask=0.48),
        # Bucket edges: 0.05 -> 5-8%, 0.12 -> 12%+ (E2 final 70-75, total 145).
        _settled(
            pick_id="c1",
            model_id=TOTAL,
            market_type="total",
            selection="over",
            line=140.5,
            edge=0.05,
            event_id="E2",
            result="win",
            away_score=70,
            home_score=75,
        ),
        _settled(
            pick_id="c2",
            model_id=TOTAL,
            market_type="total",
            selection="under",
            line=140.5,
            edge=0.12,
            ask=0.60,
            event_id="E2",
            result="loss",
            away_score=70,
            home_score=75,
        ),
        # Non-BBO-only keys are not bucketed.
        _row(
            pick_id="d1",
            model_id=TOTAL,
            market_type="total",
            selection="over",
            line=150.5,
            event_id="E3",
            provenance="",
        ),
        _row(
            pick_id="d2",
            model_id=TOTAL,
            market_type="total",
            selection="over",
            line=150.5,
            event_id="E4",
            provenance="indicative_slate",
        ),
        # Collision: E8 carries an archived row of another model.
        _row(pick_id="e1", event_id="E8"),
        _row(pick_id="e2", model_id="ncaab-tempo-v3", status="archived", event_id="E8"),
        # Out of scope: spread-v7 moneyline, and spread-v7 before 2026-11-21.
        _row(pick_id="f1", market_type="moneyline", selection="home", line=None, event_id="E5"),
        _row(pick_id="f2", created_at_utc="2026-11-20T23:59:59Z", event_id="E6"),
        # Pending: no scores; conflicting scores across the event's settled rows.
        _row(
            pick_id="g1",
            model_id=TOTAL,
            market_type="total",
            selection="under",
            line=139.5,
            status="open",
            event_id="E9",
        ),
        _settled(
            pick_id="h1",
            model_id=TOTAL,
            market_type="total",
            selection="over",
            line=139.5,
            event_id="E10",
            result="win",
            away_score=70,
            home_score=75,
        ),
        # Negative first-sighting edge: not bucketed even though a later re-price is positive.
        _row(
            pick_id="i1",
            model_id=TOTAL,
            market_type="total",
            selection="over",
            line=130.5,
            edge=-0.02,
            event_id="E11",
        ),
        _row(
            pick_id="i2",
            model_id=TOTAL,
            market_type="total",
            selection="over",
            line=130.5,
            edge=0.09,
            created_at_utc="2026-11-22T11:00:00Z",
            event_id="E11",
        ),
    ]


def _report() -> dict[str, Any]:
    # The E10 conflict comes from another model's settled row on that event.
    return bucket_report(_fixture(), archived_event_ids=(), event_scores={"E10": {(60, 61)}})


def test_first_sighting_counts_the_earliest_bbo_row_at_its_own_line() -> None:
    spread = _report()["models"][SPREAD]["buckets"]
    assert spread["5-8%"]["n"] == 1
    assert spread["5-8%"]["wins"] == 1  # graded at -3.5, not the settled re-price at -4.5
    assert spread["12%+"]["n"] == 0
    assert spread["8-12%"]["pushes"] == 1


def test_first_bbo_row_wins_even_when_an_earlier_non_bbo_row_exists() -> None:
    rows = [
        _row(pick_id="x1", provenance="indicative_slate", created_at_utc="2026-11-22T08:00:00Z", edge=0.20),
        _row(pick_id="x2"),
        _settled(pick_id="x3", created_at_utc="2026-11-22T12:00:00Z", away_score=70, home_score=74),
    ]
    model = bucket_report(rows)["models"][SPREAD]
    assert model["buckets"]["5-8%"]["wins"] == 1
    assert model["bbo_first_after_non_bbo_row"] == 1


def test_bucket_edges_are_half_open() -> None:
    assert edge_bucket(0.0) == "<5%"
    assert edge_bucket(0.0499) == "<5%"
    assert edge_bucket(0.05) == "5-8%"
    assert edge_bucket(0.08) == "8-12%"
    assert edge_bucket(0.12) == "12%+"
    assert edge_bucket(-0.001) is None
    total = _report()["models"][TOTAL]["buckets"]
    assert (total["5-8%"]["wins"], total["5-8%"]["losses"]) == (1, 0)
    assert (total["12%+"]["wins"], total["12%+"]["losses"]) == (0, 1)


def test_non_bbo_keys_are_counted_by_provenance_not_bucketed() -> None:
    model = _report()["models"][TOTAL]
    assert model["unbucketed_first_sightings"] == {"(blank)": 1, "indicative_slate": 1}


def test_collision_events_are_excluded() -> None:
    report = _report()
    assert report["models"][SPREAD]["excluded_collision_keys"] == 1
    assert report["excluded_collision_keys"] == 1
    by_arg = bucket_report([_row(pick_id="z", event_id="E77")], archived_event_ids={"E77"})
    assert by_arg["models"][SPREAD]["excluded_collision_keys"] == 1


def test_scope_filters_spread_v7_moneyline_and_pre_cutoff_rows() -> None:
    model = _report()["models"][SPREAD]
    # a1, a2, b1, e1 are in scope; f1 (moneyline) and f2 (11-20) are not.
    assert model["raw_rows"] == 4
    assert model["keys"] == 3


def test_pending_and_conflicting_scores() -> None:
    report = _report()
    total = report["models"][TOTAL]
    assert total["total"]["pending"] == 2
    assert total["buckets"]["5-8%"]["pending"] == 2
    assert report["conflicting_score_events"] == ["E10"]
    assert total["below_zero_first_sightings"] == 1
    # A conflict on an unbucketed (non-BBO) key is still surfaced ledger-wide.
    unbucketed = bucket_report(
        [_settled(pick_id="u1", provenance="indicative_slate", away_score=0, home_score=20)],
        event_scores={"E1": {(46, 79)}},
    )
    assert unbucketed["conflicting_score_events"] == []
    assert unbucketed["conflicting_score_events_all"] == ["E1"]
    assert "anywhere in the NCAAB ledger: 1 (E1)" in render_markdown(unbucketed)


def test_worked_z_and_fee_netted_roi() -> None:
    stats = cell_stats([(True, 0.50), (True, 0.50), (False, 0.60)])
    assert stats["n"] == 3 and stats["wins"] == 2 and stats["losses"] == 1
    assert stats["z"] == pytest.approx((2 - 1.6) / math.sqrt(0.25 + 0.25 + 0.24))
    assert stats["roi_net"] == pytest.approx(((1 / 0.5175 - 1) * 2 - 1) / 3)
    assert stats["roi_gross"] == pytest.approx(((1 / 0.5 - 1) * 2 - 1) / 3)
    assert stats["hit_rate"] == pytest.approx(2 / 3)
    assert stats["mean_ask"] == pytest.approx(1.6 / 3)
    assert cell_stats([])["z"] is None


def test_worked_numbers_through_bucket_report() -> None:
    rows = []
    for i, (ask, away, home) in enumerate([(0.50, 60, 70), (0.50, 60, 70), (0.60, 70, 60)]):
        rows.append(
            _settled(
                pick_id=f"m{i}",
                model_id=ML,
                market_type="moneyline",
                selection="home",
                line=None,
                edge=0.09,
                ask=ask,
                event_id=f"M{i}",
                away_score=away,
                home_score=home,
            )
        )
    cell = bucket_report(rows)["models"][ML]["buckets"]["8-12%"]
    assert cell["z"] == pytest.approx((2 - 1.6) / math.sqrt(0.74))
    assert cell["roi_net"] == pytest.approx(((1 / 0.5175 - 1) * 2 - 1) / 3)


def test_regrade_agreement_flags_a_mismatch() -> None:
    rows = _fixture() + [
        _settled(
            pick_id="bad",
            line=-4.5,
            created_at_utc="2026-11-23T00:00:00Z",
            event_id="E20",
            result="win",
            away_score=70,
            home_score=74,
        ),
    ]
    agreement = bucket_report(rows)["regrade_agreement"]
    # a2, c1, c2, h1 agree; "bad" is a stored win that grades as a loss.
    assert agreement["checked"] == 5
    assert agreement["agree"] == 4
    assert [d["pick_id"] for d in agreement["disagreements"]] == ["bad"]


def test_render_uses_percent_only() -> None:
    text = render_markdown(_report())
    assert "%" in text
    assert "odds" not in text.lower()
    assert "| 5-8% | 1-0 |" in text


def _make_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE ledger_records (pick_id TEXT, ledger_tier TEXT, sport TEXT, event_id TEXT, "
        "market_type TEXT, selection TEXT, line REAL, model_id TEXT, market_probability REAL, edge REAL, "
        "status TEXT, result TEXT, created_at_utc TEXT, decision_payload_json TEXT)"
    )
    rows = [
        (
            "a1",
            "flat",
            "ncaab",
            "E1",
            "spread",
            "home",
            -3.5,
            SPREAD,
            0.5,
            0.06,
            "superseded",
            None,
            "2026-11-22T10:00:00Z",
            {"market_quote_provenance": BBO_PROVENANCE},
        ),
        (
            "a2",
            "flat",
            "ncaab",
            "E1",
            "spread",
            "home",
            -4.5,
            SPREAD,
            0.55,
            0.13,
            "settled",
            "loss",
            "2026-11-22T12:00:00Z",
            {"market_quote_provenance": BBO_PROVENANCE, "away_score": "70", "home_score": "74"},
        ),
        (
            "a2",
            "main",
            "ncaab",
            "E1",
            "spread",
            "home",
            -4.5,
            SPREAD,
            0.55,
            0.13,
            "settled",
            "loss",
            "2026-11-22T12:00:00Z",
            {"market_quote_provenance": BBO_PROVENANCE, "away_score": "70", "home_score": "74"},
        ),
        (
            "o1",
            "main",
            "ncaab",
            "E2",
            "spread",
            "home",
            1.5,
            "ncaab-spread-v6",
            0.5,
            0.1,
            "settled",
            "win",
            "2026-11-22T12:00:00Z",
            {"away_score": "60", "home_score": "65"},
        ),
        (
            "o2",
            "flat",
            "ncaab",
            "E3",
            "spread",
            "home",
            1.5,
            "ncaab-tempo-v3",
            0.5,
            0.1,
            "archived",
            None,
            "2026-11-18T12:00:00Z",
            {},
        ),
    ]
    conn.executemany(
        "INSERT INTO ledger_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [(*r[:13], json.dumps(r[13])) for r in rows],
    )
    conn.commit()
    conn.close()


def test_load_reads_flat_only_and_event_context(tmp_path: Path) -> None:
    db = tmp_path / "ledgers.db"
    _make_db(db)
    rows = load_rows(db)
    assert sorted(r["pick_id"] for r in rows) == ["a1", "a2"]
    by_id = {r["pick_id"]: r for r in rows}
    assert (by_id["a2"]["away_score"], by_id["a2"]["home_score"]) == (70, 74)
    assert by_id["a1"]["away_score"] is None
    context = load_event_context(db)
    assert context.archived_event_ids == {"E3"}
    assert context.scores == {"E1": {(70, 74)}, "E2": {(60, 65)}}


def test_main_writes_markdown_and_never_writes_the_db(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    db = tmp_path / "ledgers.db"
    _make_db(db)
    before = db.read_bytes()
    out = tmp_path / "report.md"
    assert main(["--ledgers-db", str(db), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "ledgers_db:" in printed and "rows: 2" in printed and "regrade_agreement: 1/1" in printed
    assert "| 5-8% | 1-0 |" in out.read_text(encoding="utf-8")
    assert db.read_bytes() == before


def test_missing_db_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_rows(tmp_path / "absent.db")
