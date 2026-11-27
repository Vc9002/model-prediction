"""Prior-season guard tests for quick-261127-3kq (synthetic fixtures under tmp_path only)."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import sqlite3
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import ncaaf_common_261127 as nc


def _rows() -> list[dict]:
    return [
        {"event_id": "1", "season": 2019, "start_utc": "2019-09-07T16:00Z", "margin": 7.0, "total": 50.0},
        {"event_id": "2", "season": 2025, "start_utc": "2026-01-09T00:30Z", "margin": -3.0, "total": 41.0},
        {"event_id": "3", "season": 2026, "start_utc": "2026-09-05T16:00Z", "margin": 10.0, "total": 60.0},
        {"event_id": "4", "season": 2025, "start_utc": "2026-08-15T16:00Z", "margin": 1.0, "total": 44.0},
        {"event_id": "5", "season": "", "start_utc": "2019-09-07T16:00Z", "margin": 2.0, "total": 45.0},
        {"event_id": "6", "season": 2019, "start_utc": None, "margin": 2.0, "total": 45.0},
    ]


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_rule_on_rows():
    assert not nc.is_prior_season(2026, "2026-09-05T16:00Z")
    assert not nc.is_prior_season(2025, "2026-08-15T16:00Z")
    assert nc.is_prior_season(2025, "2026-01-09T00:30Z")
    assert not nc.is_prior_season("", "2019-09-07T16:00Z")
    assert not nc.is_prior_season(2019, None)
    assert not nc.is_prior_season(2019, "not a date")
    assert not nc.is_prior_season(True, "2019-09-07")


def test_season_of_january_bowl():
    assert nc.season_of("2026-01-09T00:30Z") == 2025
    assert nc.season_of("2026-08-29T16:00Z") == 2026
    assert nc.season_of("2025-12-31") == 2025


def test_loader_drops_and_refuses(tmp_path):
    src = _write(tmp_path / "rows.jsonl", _rows())
    rows, audit = nc.load_prior_season_jsonl(src, "season", "start_utc")
    assert [r["event_id"] for r in rows] == ["1", "2"]
    assert audit.rows_read == 6
    assert audit.rows_dropped_current_season == 2
    assert audit.rows_refused_unverifiable == 2
    assert audit.max_season_kept == 2025
    assert audit.max_kickoff_kept == "2026-01-09T00:30:00Z"
    assert audit.dropped_event_ids == {"3", "4"}


def test_loader_season_of_and_crosswalk(tmp_path):
    src = _write(
        tmp_path / "snap.jsonl",
        [
            {"event_id": "a", "start_utc": "2026-01-09T00:30Z"},
            {"event_id": "b", "start_utc": "2026-09-05T00:30Z"},
        ],
    )
    rows, audit = nc.load_prior_season_jsonl(src, None, "start_utc")
    assert [r["event_id"] for r in rows] == ["a"] and audit.season_source == "season_of(kickoff)"
    lines = _write(tmp_path / "lines.jsonl", [{"event_id": "a", "x": 1}, {"event_id": "zz", "x": 2}])
    cw = {"a": (2025, "2026-01-09T00:30Z")}
    rows, audit = nc.load_prior_season_jsonl(lines, None, None, crosswalk=cw)
    assert [r["event_id"] for r in rows] == ["a"] and audit.rows_refused_unverifiable == 1


def test_write_prior_season_copy(tmp_path):
    src = _write(tmp_path / "rows.jsonl", _rows())
    out = nc.write_prior_season_copy(src, tmp_path / "copy" / "rows.jsonl", "season", "start_utc")
    kept = [json.loads(x) for x in (tmp_path / "copy" / "rows.jsonl").read_text().splitlines()]
    assert {r["event_id"] for r in kept} == {"1", "2"}
    assert out["rows_dropped_current_season"] == 2  # the fixture's two current-season rows
    assert out["copy_sha256"] == nc.file_sha256(tmp_path / "copy" / "rows.jsonl")
    assert out["max_season_kept"] == 2025 and out["max_kickoff_kept"] < "2026-08-01"


def test_v5_rows_sha_prefix_override(tmp_path, monkeypatch):
    v7 = importlib.import_module("cfb_v7_fit")
    row = {"event_id": "1", "season": 2019, "start_utc": "2019-09-07T16:00Z", "date": "2019-09-07"}
    src = _write(tmp_path / "v5.jsonl", [row])
    copy = tmp_path / "v5_copy.jsonl"
    audit = nc.write_prior_season_copy(src, copy, "season", "start_utc")
    monkeypatch.setattr(v7, "V5_ROWS", copy)
    monkeypatch.setattr(v7, "V5_ROWS_SHA_PREFIX", audit["copy_sha256"][:16])
    assert [r["event_id"] for r in v7.load_eval_rows()] == ["1"]
    monkeypatch.setattr(v7, "V5_ROWS_SHA_PREFIX", "68caa21f0fc0f4e3")
    with pytest.raises(SystemExit):
        v7.load_eval_rows()


def test_join_outcomes(tmp_path):
    src = _write(tmp_path / "v5.jsonl", _rows())
    prefix = nc.file_sha256(src)[:16]
    out, audit = nc.join_outcomes(["1", "2"], source=src, sha_prefix=prefix)
    assert out["2"] == {"margin": -3.0, "total": 41.0}
    assert audit["n_current_season"] == 0 and audit["max_season"] == 2025
    assert audit["max_kickoff_utc"] < "2026-08-01" and audit["n_joined"] == 2
    with pytest.raises(nc.CurrentSeasonOutcomeError):
        nc.join_outcomes(["1", "3"], source=src, sha_prefix=prefix)
    with pytest.raises(nc.CurrentSeasonOutcomeError):
        nc.join_outcomes(["4"], source=src, sha_prefix=prefix)
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.join_outcomes(["1"], source=src, sha_prefix="0000")
    with pytest.raises(KeyError):
        nc.join_outcomes(["999"], source=src, sha_prefix=prefix)


def test_path_guard():
    base = Path("data") / "research" / "ncaaf_v7" / "raw"
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.guard_path(base / "2026" / "401.json.gz")
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.guard_path(Path("data/research/ncaaf_v6/espn_lines_20261114.jsonl"))
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.raw_pbp_dir(2026)
    assert nc.guard_path(base / "2025" / "401.json.gz").name == "401.json.gz"


def test_ledger_sql_whitelist(tmp_path):
    sql, _names = nc.build_ledger_sql()
    low = sql.lower()
    for bad in nc.LEDGER_FORBIDDEN:
        assert bad not in low
    assert "closing_" not in low and "american" not in low
    assert "pnl" not in low
    for bad in ("result", "pnl_units", "home_score", "closing_line", "american_odds", "probability_clv"):
        with pytest.raises(nc.PriorSeasonGuardError):
            nc.build_ledger_sql(columns=("pick_id", bad))
        with pytest.raises(nc.PriorSeasonGuardError):
            nc.build_ledger_sql(json_fields=(bad,))
    with pytest.raises(nc.PriorSeasonGuardError):
        nc.build_ledger_sql(columns=("not_listed",))
    db = tmp_path / "ledgers.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE ledger_records (pick_id, model_id, market_type, selection, line, edge, "
        "market_probability, status, created_at_utc, event_id, ledger_tier, sport, result, "
        "decision_payload_json)"
    )
    payload = json.dumps({"market_quote_provenance": "decision_time_executable_quote", "home_score": 3})
    conn.execute(
        "INSERT INTO ledger_records VALUES ('p','m','spread','home',-3.5,0.06,0.52,'open',"
        "'2026-11-20T00:00:00Z','e','flat','ncaaf','win',?)",
        (payload,),
    )
    conn.commit()
    conn.close()
    rows, cols = nc.ledger_counts(db)
    assert rows[0]["market_quote_provenance"] == "decision_time_executable_quote"
    assert not set(cols) & nc.LEDGER_FORBIDDEN and "result" not in rows[0]


def test_canonical_sha256():
    rule = {"id": "r", "grid": [1, 2], "nested": {"b": 1, "a": 2}}
    again = json.loads(json.dumps({"nested": {"a": 2, "b": 1}, "grid": [1, 2], "id": "r"}))
    assert nc.canonical_sha256(rule) == nc.canonical_sha256(again)
    expect = hashlib.sha256(b'{"grid":[1,2],"id":"r","nested":{"a":2,"b":1}}').hexdigest()
    assert nc.canonical_sha256(rule) == expect
    for key, val in (("id", "r2"), ("grid", [1, 3]), ("nested", {"a": 2, "b": 2})):
        assert nc.canonical_sha256({**rule, key: val}) != nc.canonical_sha256(rule)


def test_split_boundaries_complete_dates():
    dates = [f"2019-09-0{1 + i // 10}" for i in range(50)] + ["2019-09-07"] * 7
    b = nc.split_boundaries(dates)
    assert next(iter(inspect.signature(nc.split_boundaries).parameters)) == "dates"
    windows: dict[str, set[str]] = {}
    for d in dates:
        windows.setdefault(d, set()).add(nc.window_of(d, b))
    assert all(len(w) == 1 for w in windows.values())  # no date straddles two windows
    assert b["n_train"] + b["n_validation"] + b["n_holdout"] == len(dates)
    assert b["n_train"] >= 0.6 * len(dates) and b["train_end_date"] < b["validation_end_date"]
    with pytest.raises(ValueError):
        nc.split_boundaries(["2019-09-01", "margin=7"])


def test_eastern_date():
    assert nc.eastern_date("2016-08-27T02:00Z") == "2016-08-26"


def test_fee_netted_roi_matches_cell_stats():
    from model_prediction.ncaab_first_sighting_report import cell_stats

    vp = nc.verdict_price()
    assert abs(vp["all_in"] - 0.52749) < 1e-5
    graded = [True, False, True, True, False, False, True]
    st = cell_stats([(w, vp["price"]) for w in graded])
    assert abs(nc.roi_at(graded, vp["price"]) - st["roi_net"]) < 1e-12
    assert abs(nc.roi_at(graded, vp["price"], fee=False) - st["roi_gross"]) < 1e-12


def test_audit_assertion():
    good = nc.prior_season_audit(
        {"x": {"max_season_kept": 2025, "max_kickoff_kept": "2026-01-20T00:00:00Z"}},
        {"n_joined": 3, "max_season": 2025, "max_kickoff_utc": "2026-01-20T00:00:00Z", "n_current_season": 0},
    )
    nc.assert_prior_season_audit(good)
    for bad in (
        {**good, "outcome_join": {**good["outcome_join"], "max_season": 2026}},
        {**good, "outcome_join": {**good["outcome_join"], "n_current_season": 1}},
        {**good, "files": {"x": {"max_season_kept": 2025, "max_kickoff_kept": "2026-09-01T00:00:00Z"}}},
    ):
        with pytest.raises(nc.PriorSeasonGuardError):
            nc.assert_prior_season_audit(bad)


def test_no_american_odds_token():
    nc.assert_no_american_odds("break-even 52.75% (52.75 cents all-in), margin -3.5, MAE 13.07")
    for bad in ("price -110", "line +120 here"):
        with pytest.raises(nc.PriorSeasonGuardError):
            nc.assert_no_american_odds(bad)
