"""quick-261127-3kr T1: current-season guard, outcome-free inventory, base builders, baseline card.

Synthetic fixtures under tmp_path only; no MODEL_PREDICTION_* env var is needed or read.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[2] / "scripts" / "nba_research" / "lab_261127"
# The NCAAB lab also ships a bare ``lab_common`` module. Import ours with the others' entries set aside,
# then restore them, so one pytest process can collect both labs without binding the wrong module.
_LAB_MODULES = ("lab_common", "baseline", "build_base", "inventory")
_saved = {name: sys.modules.pop(name) for name in _LAB_MODULES if name in sys.modules}
sys.path.insert(0, str(LAB))
try:
    import baseline
    import build_base
    import inventory
    import lab_common as lc
finally:
    sys.path.remove(str(LAB))
    for _name in _LAB_MODULES:
        sys.modules.pop(_name, None)
    sys.modules.update(_saved)
assert Path(lc.__file__).resolve().parent == LAB

SIGNED_PRICE = re.compile(r"(?<![\w.])[+-]\d{3}(?![\d.%])")


# ------------------------------------------------------------------ guard


@pytest.mark.parametrize(
    "row",
    [
        {"season_year": 2027},
        {"event_start_utc": "2026-11-20T23:00:00Z"},
        {"event_start_utc": "2026-11-20T19:00:00-0500"},
        {},
        {"season_year": 2026, "event_start_utc": "2026-10-25T23:00:00Z"},
        {"season_year": "abc"},
        {"event_start_utc": "not a date"},
    ],
)
def test_guard_refuses_current_season_and_unresolvable(row):
    with pytest.raises(lc.CurrentSeasonOutcomeError):
        lc.assert_prior_season(row)


def test_guard_accepts_prior_season_row():
    assert lc.assert_prior_season({"season_year": 2026, "event_start_utc": "2026-04-12T23:30:00Z"}) == (
        2026,
        "2026-04-12",
    )
    # 2026-07-01 00:30 UTC is still 2026-06-30 in ET.
    assert lc.assert_prior_season({"event_start_utc": "2026-07-01T00:30:00Z"})[1] == "2026-06-30"


def _sb(eid, season, start, home=100, away=90):
    return {
        "event_id": eid,
        "season_year": season,
        "event_start_utc": start,
        "home_score": home,
        "away_score": away,
        "status": "completed",
    }


def test_join_outcomes_audit_and_lookup():
    board = [
        _sb("a", 2025, "2025-01-10T00:30Z"),
        _sb("b", 2026, "2026-03-01T01:00Z", 99, 101),
        _sb("x", 2027, "2026-11-20T00:30Z"),
    ]
    rows = [
        {"event_id": "a", "season_year": 2025, "et_date": "2025-01-09"},
        {"event_id": "b", "season_year": 2026, "et_date": "2026-02-28"},
        # mislabelled: claims 2025-26 but carries a 2026-27 event id -> no score, counted unjoinable
        {"event_id": "x", "season_year": 2026, "et_date": "2026-04-01"},
    ]
    joined, audit = lc.join_outcomes(rows, board)
    assert [r["event_id"] for r in joined] == ["a", "b"]
    assert audit["n_joined"] == 2 and audit["n_unjoinable"] == 1
    assert audit["seasons"] == [2025, 2026] and all(isinstance(s, int) for s in audit["seasons"])
    assert audit["max_et_date"] == "2026-02-28" and audit["min_et_date"] == "2025-01-09"


def test_join_outcomes_raises_before_attaching_any_score():
    board = [_sb("a", 2025, "2025-01-10T00:30Z"), _sb("x", 2027, "2026-11-20T00:30Z")]
    rows = [{"event_id": "a", "season_year": 2025}, {"event_id": "x", "season_year": 2027}]
    with pytest.raises(lc.CurrentSeasonOutcomeError):
        lc.join_outcomes(rows, board)
    assert "home_score" not in rows[0]


def test_guard_selftest_exit_zero():
    assert lc.guard_selftest() == 0


# ------------------------------------------------------------------ loaders strip scores


def test_closing_line_loader_strips_scores(tmp_path, monkeypatch):
    path = tmp_path / "lines.jsonl"
    path.write_text(
        json.dumps(
            {
                "event_id": "1",
                "home_spread": -6.5,
                "total_line": 220.5,
                "away_score": 90,
                "home_score": 101,
                "ml_devig_prob_home": 0.7,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(build_base, "ARCHIVE", path)
    lines = build_base.load_archive_lines()
    assert lines["1"]["line_margin"] == 6.5
    assert not {"away_score", "home_score"} & set(lines["1"])


def test_harness_row_loaders_strip_scores(tmp_path):
    row = {
        "date": "2025-01-05",
        "event_id": "9",
        "season_year": 2025,
        "season_type": "regular-season",
        "home": "H",
        "away": "A",
        "home_score": 100,
        "away_score": 90,
        "line_margin": 3.0,
        "line_total": 220.0,
        "model_margin": 2.0,
        "margin_sd": 14.0,
        "model_total": 221.0,
        "total_sd": 18.0,
        "p_away_cover": 0.45,
        "p_over": 0.52,
        "p_home_ml": 0.6,
        "history_n": 300,
        "basis": {"est_possessions": 99.0},
    }
    served = build_base.served_row({n: row for n in build_base.ENGINES}, 0.105)
    assert not {"home_score", "away_score"} & set(served)
    path = tmp_path / "v9.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    cached = baseline.load_cached_rows(path)
    assert not {"home_score", "away_score"} & set(cached[0])


def test_line_conventions_fixture():
    # Home favoured by 5.5: archive home_spread -5.5, ESPN close_home_spread -5.5, tr AWAY-signed line +5.5.
    assert lc.to_home_margin_line(-5.5, "archive_home_spread") == 5.5
    assert lc.to_home_margin_line(-5.5, "espn_home_spread") == 5.5
    assert lc.to_home_margin_line(5.5, "tr_away_signed") == 5.5
    assert lc.to_home_margin_line(5.5, "harness") == 5.5
    with pytest.raises(ValueError):
        lc.to_home_margin_line(1.0, "american")


# ------------------------------------------------------------------ inventory


def test_inventory_sql_selects_no_banned_field():
    identifiers = set(re.findall(r"[A-Za-z_]+", inventory.INVENTORY_SQL))
    assert not identifiers & lc.BANNED_LEDGER_FIELDS
    assert not set(inventory.COLUMNS) & lc.BANNED_LEDGER_FIELDS


def _row(pick, created, sel, edge, prov="decision_time_executable_quote", **extra):
    base = {
        "pick_id": pick,
        "model_id": "m",
        "market_type": "spread",
        "selection": sel,
        "line": 3.5,
        "edge": edge,
        "market_probability": 0.5,
        "status": "superseded",
        "created_at_utc": created,
        "event_id": "e1",
        "provenance": prov,
        "quote_source": "polymarket_us",
        "quote_timestamp_valid": "True",
        "quote_reconstructed": "False",
        "snapshot_path": None,
        "snapshot_record_id": None,
        "home_team": "Home",
        "away_team": "Away",
    }
    return {**base, **extra}


def test_first_sighting_flips_and_bucket_changes():
    rows = [
        _row("p0", "2026-11-01T10:00Z", "home", 0.09, prov=""),  # earlier but non-qualifying
        _row("p1", "2026-11-01T11:00Z", "home", 0.06),
        _row("p2", "2026-11-01T12:00Z", "home", 0.13),
        _row("p3", "2026-11-01T13:00Z", "away", 0.02),
    ]
    fs = inventory.first_sightings(rows)
    assert fs[("e1", "spread", "home")]["first"]["pick_id"] == "p1"
    assert inventory.side_flips(rows) == (1, 1)
    out = inventory.model_inventory(rows, inventory.SnapshotIndex())
    assert out["first_to_last_bucket_changes"] == 1  # home: 5-8% first -> 12%+ last
    banned = ("score", "result", "pnl", "closing")

    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield str(k)
                yield from keys(v)

    assert not [k for k in keys(out) if any(b in k for b in banned)]


def test_snapshot_ask_recovery(tmp_path):
    snap = {
        "event_id": "1",
        "market_type": "spread",
        "team": "Away",
        "line": 4.5,
        "observed_at_utc": "x",
        "long": {"ask": 0.47, "description": "+4.50"},
        "short": {"ask": 0.55, "description": "-4.50"},
    }
    path = tmp_path / "polymarket_snapshots.jsonl"
    path.write_text(json.dumps({**snap, "_local": 1}) + "\n", encoding="utf-8")
    rid = hashlib.sha256(json.dumps(snap, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    index = inventory.SnapshotIndex()
    rec, why = index.lookup(str(path), rid)
    assert why == "ok"
    assert inventory.recovered_ask(
        {"selection": "away", "market_type": "spread", "home_team": "Home", "away_team": "Away"}, rec
    ) == (0.47, "ok")
    assert inventory.recovered_ask(
        {"selection": "home", "market_type": "spread", "home_team": "Home", "away_team": "Away"}, rec
    ) == (0.55, "ok")
    assert index.lookup(str(path), "0" * 64) == (None, "hash_not_found")
    assert index.lookup(str(tmp_path / "missing.jsonl"), rid) == (None, "missing_file")


# ------------------------------------------------------------------ replay root and replay


def test_replay_root_writer_and_replay_end_date(tmp_path):
    recs = []
    for i in range(30):
        day = 1 + i % 28
        recs.append(
            {
                "event_id": f"g{i}",
                "season_year": 2026,
                "event_start_utc": f"2026-03-{day:02d}T23:00Z",
                "away_team": "A",
                "home_team": "B",
                "away_score": 90,
                "home_score": 95,
                "season_type": "regular-season",
                "competition_type": "STD",
                "league": "NBA",
                "status": "completed",
                "home_team_id": "1",
                "away_team_id": "2",
            }
        )
    recs.append({**recs[0], "event_id": "cur", "season_year": 2027, "event_start_utc": "2026-11-20T23:00Z"})
    rows = build_base.replay_root_rows(recs)
    assert all(int(r["season_year"]) <= 2026 for r in rows) and len(rows) == 30
    # A root that (wrongly) holds a 2026-27 game still never emits it with end_date 2026-07-01.
    games = tmp_path / "processed" / "nba" / "games.jsonl"
    games.parent.mkdir(parents=True)
    games.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    from model_prediction.features.base import FeatureStore
    from model_prediction.nba_replay_harness import ClosingLine, EngineSpec, replay

    lines = {r["event_id"]: ClosingLine(r["event_id"], 2.0, 220.0) for r in recs}
    out = replay(
        FeatureStore(tmp_path),
        [EngineSpec("dummy", lambda h, u, d: [])],
        lines,
        end_date=lc.OUTCOME_DATE_CUTOFF_ET,
        min_history=1,
    )
    assert out["dummy"] and all(r["event_id"] != "cur" and r["date"] < "2026-07-01" for r in out["dummy"])


# ------------------------------------------------------------------ parsing helpers


def test_summary_allowlist_drops_leaky_keys():
    payload = {
        "boxscore": {},
        "plays": [],
        "header": {},
        "gameInfo": {},
        "standings": {"x": 1},
        "odds": [],
        "pickcenter": [],
        "injuries": [],
    }
    assert set(build_base.allowlisted(payload)) == {"boxscore", "plays", "header", "gameInfo"}


def test_possessions_formula():
    a = {"fga": 88, "orb": 10, "tov": 14, "fta": 20}
    b = {"fga": 80, "orb": 12, "tov": 12, "fta": 25}
    assert lc.possessions(88, 10, 14, 20) == pytest.approx(100.8)
    assert lc.game_possessions(a, b) == pytest.approx((100.8 + 91.0) / 2)


def test_garbage_and_clutch_rules():
    assert lc.is_garbage_time(4, 600, 26) and not lc.is_garbage_time(4, 600, 24)
    assert lc.is_garbage_time(4, 400, 20) and not lc.is_garbage_time(4, 400, 19)
    assert lc.is_garbage_time(4, 100, 15) and not lc.is_garbage_time(3, 100, 40)
    assert lc.is_clutch(4, 200, 5) and lc.is_clutch(5, 30, -3) and not lc.is_clutch(4, 400, 2)


def test_shot_zones():
    assert (
        build_base.shot_zone({"text": "X makes 26-foot three point jumper", "pointsAttempted": 3})[0]
        == "three"
    )
    assert build_base.shot_zone({"text": "X makes 3-foot two point shot"})[0] == "rim"
    assert build_base.shot_zone({"text": "X misses 15-foot jumper"})[0] == "mid"
    assert build_base.shot_zone({"text": "X makes driving layup"}) == ("rim", "keyword")
    assert build_base.shot_zone({"text": "X makes shot", "coordinate": {"x": 25, "y": 2}}) == (
        "rim",
        "coordinate",
    )


# ------------------------------------------------------------------ hashing and pin


def test_canonical_hash_stable_and_sensitive():
    rule = {"id": "r", "grid": [1, 2], "nested": {"a": 1.5}}
    assert lc.canonical_sha256(rule) == lc.canonical_sha256(json.loads(json.dumps(rule, indent=3)))
    for key, value in (("id", "s"), ("grid", [1, 3]), ("nested", {"a": 1.6})):
        assert lc.canonical_sha256({**rule, key: value}) != lc.canonical_sha256(rule)
    real = LAB / "rule_baseline_261127.json"
    if real.exists():
        data = json.loads(real.read_text(encoding="utf-8"))
        edited = {**data, "statement": data["statement"] + "x"}
        assert lc.canonical_sha256(edited) != lc.canonical_sha256(data)


def test_verify_pin_refuses_hash_mismatch(tmp_path):
    rule = tmp_path / "rule.json"
    rule.write_text(json.dumps({"id": "r"}), encoding="utf-8")
    sha = tmp_path / "rule.sha256"
    sha.write_text("0" * 64 + "  rule.json\n", encoding="utf-8")
    with pytest.raises(lc.PinError):
        lc.verify_pin(rule, sha, repo=tmp_path)


# ------------------------------------------------------------------ tracer: synthetic outcome leg + card


def _synthetic_rule():
    return json.loads((LAB / "rule_baseline_261127.json").read_text(encoding="utf-8")) | {
        "bootstrap": {"draws": 200, "seed": 17}
    }


def test_tracer_synthetic_baseline_and_card():
    rng = np.random.default_rng(3)
    board, served = [], []
    for i in range(240):
        day = f"2025-{1 + i // 28 % 3:02d}-{1 + i % 28:02d}"
        line = float(rng.normal(0, 6))
        margin = round(line + rng.normal(0, 12))
        home = 110 + max(margin, -40)
        away = 110
        eid = f"s{i}"
        board.append(_sb(eid, 2025, f"{day}T23:30Z", home, away))
        p_away = float(np.clip(0.5 + rng.normal(0, 0.05), 0.05, 0.95))
        served.append(
            {
                "event_id": eid,
                "season_year": 2025,
                "et_date": day,
                "line_margin": line,
                "line_total": 220.0,
                "v9_model_margin": line + rng.normal(0, 2),
                "v9_p_away_cover": p_away,
                "v91t_model_total": 221.0,
                "v92_p_over": 0.51,
                "lr5_p_home": 0.55,
                "ml_close_devig_home": 0.52,
            }
        )
    joined, audit = lc.join_outcomes(served, board)
    assert audit["n_joined"] == 240 and max(audit["seasons"]) <= 2026
    rule = _synthetic_rule()
    res = baseline.score_window(joined, rule)
    assert res["v9_spread"]["point"]["n"] == 240
    assert 0 < res["v9_spread"]["cover"]["brier"]["point"] < 0.5
    results = {
        "rule_id": rule["id"],
        "rule_sha256": "f" * 64,
        "outcome_join_audit": audit,
        "windows": {"all": {**res, "flags": []}},
        "target_a_branch": "fallback",
        "anchor_v10_proxy": "NOT-COMPUTABLE",
        "g1_reproduction": {
            "n_joined": 762,
            "expected_n": 762,
            "pass": True,
            "got": {"close_rmse_spread": 13.967, "close_rmse_total": 18.183, "v9_rmse_spread": 14.591},
            "targets": {"close_rmse_spread": 13.967, "close_rmse_total": 18.183, "v9_rmse_spread": 14.591},
        },
    }
    inv = {
        "ledger": {
            "per_model": {
                "m": {
                    "spread": {
                        "raw_rows": 10,
                        "distinct_keys": 2,
                        "qualifying_first_sighting_keys": 2,
                        "reprice_inflation_rows_per_key": 5.0,
                        "side_flips_first_vs_last": {"flipped_event_markets": 1, "event_markets": 2},
                        "first_to_last_bucket_changes": 1,
                        "first_sighting_edge_buckets": {"0-5%": 2},
                        "stored_vs_recovered_ask_cents": {"median_abs": 0.02, "p95_abs": 0.08},
                    }
                }
            }
        }
    }
    card = baseline.render_card(results, inv)
    assert "What this replaces" in card and "operator" in card
    assert not SIGNED_PRICE.search(card), SIGNED_PRICE.findall(card)


def test_g1_gate_runs_through_guarded_join(tmp_path, monkeypatch):
    rows, board = [], []
    from datetime import date, timedelta

    for i in range(40):
        day = (date(2025, 11, 3) + timedelta(days=i)).isoformat()
        rows.append(
            {
                "date": day,
                "event_id": f"g{i}",
                "season_year": 2026,
                "season_type": "regular-season",
                "line_margin": 2.0,
                "line_total": 220.0,
                "model_margin": 1.0 + (i % 5) * 0.3,
                "model_total": 221.0 + (i % 4),
                "p_away_cover": 0.5,
                "p_over": 0.5,
                "home_score": 999,
                "away_score": 999,
            }
        )
        board.append(_sb(f"g{i}", 2026, f"{day}T23:30Z", 105 + i % 3, 100))
    (tmp_path / "v9.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(baseline, "HARNESS", tmp_path)
    rule = _synthetic_rule()
    gate, audit = baseline.g1_gate(rule, board)
    assert audit["n_joined"] == 40 and gate["pass"] is False  # synthetic numbers miss the targets
    # scores come from the scoreboard, never from the cached rows (999 would give a huge RMSE)
    assert gate["got"]["close_rmse_spread"] < 10


def test_split_of_boundaries():
    assert lc.split_of("2023-01-04", "2023-01-05", "2024-12-03") == "train"
    assert lc.split_of("2023-01-05", "2023-01-05", "2024-12-03") == "validation"
    assert lc.split_of("2024-12-03", "2023-01-05", "2024-12-03") == "holdout"


def test_parquet_keeps_sparse_columns(tmp_path):
    import pyarrow.parquet as pq

    rows = [
        {"event_id": "a", "has_pbp": True},
        {"event_id": "b", "has_pbp": True, "clutch_pts": 4.0},
        {"event_id": "c", "has_pbp": False},
    ]
    build_base.zero_fill_pbp(rows)
    build_base._to_parquet(rows, tmp_path / "t.parquet")
    table = pq.read_table(tmp_path / "t.parquet")
    assert "clutch_pts" in table.column_names
    assert table.column("clutch_pts").to_pylist() == [0.0, 4.0, None]
