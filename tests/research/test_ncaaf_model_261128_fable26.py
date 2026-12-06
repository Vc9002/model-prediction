"""Tests of the 2026 Fable vs production comparison (quick 261129-t1d): the narrow 2026 unlock and one-read guards, the lag gap
and the T_row tightening with mutation proofs, own-line and later-close invariance, probability parity, the projection loader,
the pinned decision rule, the win-rate-difference bootstrap, the kill rule, the block-by-block read and the report.

Run alone: pytest tests/research/test_ncaaf_model_261128_fable26.py -o addopts='' -q -rs; synthetic, 2018-2024 or outcome-free
pinned data only. No 2026 or 2025 outcome, close, v5 value or ledger result is read by any test here (the positive-path test
builds its own synthetic files and redirects every loader path to them).
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "model_261128"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import nf_cmpread
import nf_common
import nf_compare
import nf_fable
import nf_fable26 as f26
import nf_fable26_pin as pin
import nf_fable26_report as report
import nf_frame
from nf_common import SealedError
from nf_lines import Close

forward_core = f26.forward_core

COEFS = {
    "I12M": {"coef": [0.1, 0.2, 0.3, 0.4]},
    "I1M": {"coef": [0.6]},
    "I1T": {"coef": [0.5]},
    "I2M": {"coef": [0.1, 0.1, 0.1]},
}


# ================================================================================================ helpers
@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A valid UnlockToken without a clean committed tree: the spec gate is stubbed (the real gate needs git state)."""
    monkeypatch.setattr(nf_common, "_spec_gate", lambda: None)
    return nf_common.UnlockToken("a" * 64, issuer=nf_common.issuer())


def claimed(tmp_path: Path, token: Any) -> Any:
    log = tmp_path / "read_log.jsonl"
    pin.claim_read(token.addendum_sha, path=log, spec_sha="s" * 64, head="h", what="test")
    return pin.unlock_after_claim(token, path=log)


def base(
    eid: str, date: str, home: str, away: str, mu_m: float, mu_t: float, kick: str = "19:00:00"
) -> dict[str, Any]:
    return {
        "event_id": eid, "season": 2026, "et_date": date, "kickoff_utc": f"{date}T{kick}Z", "home_id": home, "away_id": away,
        "mu_margin": mu_m, "mu_total": mu_t, "scale_margin": f26.SCALE_MARGIN, "min_gp": 3, "game_class": "FBS-FBS",
        "week": 5, "postseason": False,
    }  # fmt: skip


def lag_world(g2_kick: str = "19:00:00") -> tuple[list[dict[str, Any]], dict[str, Close], dict[str, str]]:
    """A and B meet on 2026-10-15 after A hosted C (10-01) and B hosted D (10-14)."""
    rows = [
        base("g1", "2026-10-01", "A", "C", 2.0, 44.0),
        base("g2", "2026-10-14", "B", "D", 1.0, 46.0, g2_kick),
        base("T", "2026-10-15", "A", "B", 0.0, 50.0),
    ]
    closes = {"g1": Close(-5.0, 50.0), "g2": Close(-2.0, 50.0), "T": Close(-99.0, 99.0)}
    presence = {"g1": "close", "g2": "close", "T": "close"}
    return rows, closes, presence


def pick(
    key: str, eid: str, *, market: str = "spread", sel: str = "home", line: float | None = -3.5, model: str = "cfb-structural-v5",
    created: str = "2026-10-15T12:00:00Z", t_row: str = "2026-10-15T09:00:00Z", mu_m: float = 0.0, mu_t: float = 50.0,
    ask: float = 0.5, result: str = "win", mapped: bool = True, opp_ask: float | None = 0.5, tier: str = "flat",
    date: str = "2026-10-15",
) -> dict[str, Any]:  # fmt: skip
    line = None if market == "moneyline" else (line if line is not None else 50.5)
    p = f26.pick_probability(market, sel, line, mu_m, mu_t) if mapped else None
    return {
        "key": f"{tier}|{key}", "pick_id": key, "ledger_tier": tier, "event_id": eid, "market": market, "selection": sel,
        "frame_selection": sel if mapped else None, "line": line, "model_id": model, "created_at_utc": created, "T_row": t_row,
        "event_start_utc": f"{date}T19:00Z", "et_date_frame": date if mapped else None, "mapped": mapped, "new_no_call": None,
        "orientation": "agree" if mapped else None, "mu_margin": mu_m if mapped else None, "mu_total": mu_t if mapped else None,
        "p_nopush": p, "ask": ask, "units": 1.0, "logged_model_probability": 0.55, "provenance_rule_label": "archived_two_sided_bbo",
        "result": result, "pnl_units": 0.9 if result == "win" else -1.0, "dedup_first": True,
        "snapshot": {"opp_eligible": opp_ask is not None, "ask_opp": opp_ask, "opp_selection": "away" if sel == "home" else "home"},
    }  # fmt: skip


def world(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[tuple[int, str], list[Any]]]:
    return {r["event_id"]: r for r in rows}, f26.team_index(rows)


# ================================================================================================ the 2026 unlock
def test_guard_2026_refusals(tmp_path: Path, token: Any) -> None:
    with pytest.raises(SealedError):
        f26.guard_2026([2026], None)
    with pytest.raises(SealedError):
        f26.guard_2026([2026], token)  # a plain UnlockToken is not the 2026 unlock
    log = tmp_path / "log.jsonl"
    for season_set in ("fable_ideas_2025_261129", "sealed_2025_2026", "anything"):
        u = f26.Fable26Unlock(token, season_set, token.addendum_sha, log, issuer=f26.fable26_issuer())
        with pytest.raises(SealedError):
            f26.guard_2026([2026], u)
    good = f26.Fable26Unlock(token, f26.SEASON_SET, token.addendum_sha, log, issuer=f26.fable26_issuer())
    with pytest.raises(SealedError):  # no claim row yet
        f26.guard_2026([2026], good)
    log.write_text(
        json.dumps({"season_set": f26.SEASON_SET, "addendum_sha256": "b" * 64}) + "\n", encoding="utf-8"
    )
    with pytest.raises(SealedError):  # a claim row with another addendum sha
        f26.guard_2026([2026], good)
    log.write_text("", encoding="utf-8")
    log.write_text(
        "\n".join(
            json.dumps({"season_set": f26.SEASON_SET, "addendum_sha256": token.addendum_sha})
            for _ in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SealedError):  # exactly one row is required
        f26.guard_2026([2026], good)


def test_guard_2026_passes_only_with_the_claim(tmp_path: Path, token: Any) -> None:
    u = claimed(tmp_path, token)
    f26.guard_2026([2026], u)
    f26.guard_2026([2025, 2026, 2024], u)
    with pytest.raises(SealedError):
        f26.guard_2026([2027], u)
    for bad in (True, None, "2026", 2026.0):
        with pytest.raises(SealedError):
            f26.guard_2026([bad], u)
    f26.guard_2026([2024, 2018], None)
    with pytest.raises(SealedError):
        f26.guard_2026([2025], None)
    with pytest.raises(SealedError):
        f26.guard_2026([2025], object())
    f26.guard_2026([2025], token)


def test_unlock_needs_the_private_issuer(token: Any, tmp_path: Path) -> None:
    with pytest.raises(SealedError):
        f26.Fable26Unlock(token, f26.SEASON_SET, token.addendum_sha, tmp_path / "x", issuer=object())
    with pytest.raises(SealedError):
        f26.Fable26Unlock(object(), f26.SEASON_SET, "a" * 64, tmp_path / "x", issuer=f26.fable26_issuer())


def test_one_read_and_preserved_rows(tmp_path: Path, token: Any) -> None:
    log = tmp_path / "read_log.jsonl"
    old = '{"season_set": "sealed_2025_2026", "x": 1}\n{"season_set": "fable_ideas_2025_261129", "x": 2}\n'
    log.write_bytes(old.encode())
    with pytest.raises(SealedError):  # nothing claimed yet
        pin.unlock_after_claim(token, path=log)
    pin.claim_read(token.addendum_sha, path=log, spec_sha="s", head="h", what="w")
    assert log.read_bytes().startswith(old.encode())
    with pytest.raises(SealedError):  # a second claim is refused, even with another addendum sha
        pin.claim_read("c" * 64, path=log, spec_sha="s", head="h", what="w")
    assert len(pin.read_log_rows(log)) == 3
    assert pin.unlock_after_claim(token, path=log).season_set == f26.SEASON_SET
    other = nf_common.UnlockToken("d" * 64, issuer=nf_common.issuer())
    with pytest.raises(SealedError):
        pin.unlock_after_claim(other, path=log)


def test_gated_functions_refuse_before_opening_a_file(monkeypatch: pytest.MonkeyPatch) -> None:
    gone = Path("does-not-exist.jsonl")
    monkeypatch.setattr(forward_core, "ESPN_LINES", (gone, gone))
    monkeypatch.setattr(nf_cmpread, "REPLAY", gone)
    monkeypatch.setattr(nf_fable, "LINES", gone)
    monkeypatch.setattr(nf_fable, "REPLAY", gone)
    refusals = f26.sealed_refusals()
    assert refusals and all(refusals.values()), [k for k, v in refusals.items() if not v]
    assert any(k.startswith("load_closes_2026|2026") for k in refusals) and any(
        k.startswith("load_2025_inputs|2025") for k in refusals
    )


# ================================================================================================ the lag at T_row
def test_row_lag_hand_computed() -> None:
    rows, closes, presence = lag_world()
    by_id, by_team = world(rows)
    lag = f26.row_lag(by_id["T"], by_team, closes, presence, nf_frame.decision_time("2026-10-15"))
    assert not lag.gap and lag.admitted == ("g1", "g2")
    # A: gap -(-5) - 2 = 3, s = 3 * 1/3; B (home of g2): gap 2 - 1 = 1, s = 1/3; x_m = A - B; totals 6 and 4: (6 + 4)/3 summed
    assert lag.term.x_m == pytest.approx(1.0 - 1.0 / 3.0)
    assert lag.term.x_t == pytest.approx(6.0 / 3.0 + 4.0 / 3.0)


def lag_gap_detected(monkeypatch_has_close: bool = False) -> bool:
    """True when a missing close row of an admitted earlier game yields LAG_GAP_BASE and the base probability exactly."""
    rows, closes, _ = lag_world()
    by_id, by_team = world(rows)
    presence = {"g2": "close", "T": "close"}  # g1 (an admitted earlier final game) has no close row on disk
    row = pick("p1", "T", mu_m=0.0, mu_t=50.0)
    out = f26.fable_row_copy(row, by_id, by_team, closes, presence, {"T": {"raw_margin": 3.0}}, COEFS)
    return (
        out["fable_status"] == f26.LAG_GAP_BASE and out["p_nopush"] == out["base_p_nopush"] == row["p_nopush"]
    )


def test_lag_gap_falls_back_to_base_and_mutation_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    assert lag_gap_detected()
    monkeypatch.setattr(f26, "has_close", lambda presence, eid: True)  # mutant: the gap rule is dropped
    assert not lag_gap_detected()  # the Fable probability moved off the base probability: the test detects it


def test_unlined_presence_is_not_a_gap() -> None:
    rows, closes, _ = lag_world()
    by_id, by_team = world(rows)
    lag = f26.row_lag(
        by_id["T"], by_team, closes, {"g1": "unlined", "g2": "close"}, nf_frame.decision_time("2026-10-15")
    )
    assert not lag.gap


def t_row_excludes_late_game() -> bool:
    """g2 kicks off 23:00Z on 10-14, so kickoff + 5 h = 04:00Z on 10-15: admitted at 09:00Z (T_G) but not at T_row 03:00Z."""
    rows, closes, presence = lag_world(g2_kick="23:00:00")
    by_id, by_team = world(rows)
    t_row = nf_common.utc_dt("2026-10-15T03:00:00Z")
    at_row = f26.row_lag(by_id["T"], by_team, closes, presence, t_row)
    at_g = f26.row_lag(by_id["T"], by_team, closes, presence, nf_frame.decision_time("2026-10-15"))
    return (
        at_row.admitted == ("g1",)
        and at_row.term.n_m_away == 0
        and at_g.admitted == ("g1", "g2")
        and at_g.term.n_m_away == 1
        and at_row.term.x_m == pytest.approx(1.0)
    )


def test_t_row_tightening_and_mutation_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    assert t_row_excludes_late_game()
    monkeypatch.setattr(f26, "admit_at", lambda t: nf_fable.admitted_earlier)  # mutant: the plain T_G rule
    assert not t_row_excludes_late_game()


def test_t_row_gap_uses_only_admitted_games(monkeypatch: pytest.MonkeyPatch) -> None:
    rows, closes, _ = lag_world(g2_kick="23:00:00")
    by_id, by_team = world(rows)
    # g2 is not admitted at T_row, so its missing close row is no gap there; at T_G it is
    t_row = nf_common.utc_dt("2026-10-15T03:00:00Z")
    assert not f26.row_lag(by_id["T"], by_team, closes, {"g1": "close"}, t_row).gap
    assert f26.row_lag(by_id["T"], by_team, closes, {"g1": "close"}, nf_frame.decision_time("2026-10-15")).gap


@pytest.fixture(scope="module")
def season2024() -> tuple[list[dict[str, Any]], dict[str, Close], list[dict[str, Any]]]:
    if not nf_fable.TABLE.exists():
        pytest.skip("the committed 2018-2024 table is missing")
    t24 = [r for r in nf_fable.read_table() if r["season"] == 2024]
    rows = nf_fable.to_base_rows(t24)
    ordered = sorted(rows, key=lambda r: (r["et_date"], r["kickoff_utc"], r["event_id"]))
    return rows, nf_fable.closes_from_table(t24), ordered[::45]


def _shift(c: Close, d: float) -> Close:
    return Close(
        None if c.home_spread_line is None else c.home_spread_line + d,
        None if c.total_line is None else c.total_line + d,
    )


def invariance_holds(season2024: Any, admit_factory: Any = None) -> bool:
    """Own-line and later-close invariance of row_lag on real 2024 games, plus a control that an earlier admitted close DOES move
    the term."""
    rows, closes, targets = season2024
    by_team = f26.team_index(rows)
    presence = dict.fromkeys(closes, "close")
    ok = True
    controlled = 0
    for g in targets:
        t = nf_frame.decision_time(g["et_date"])
        base_lag = f26.row_lag(g, by_team, closes, presence, t)
        moved = {
            e: (
                _shift(c, 7.0)
                if (
                    e == g["event_id"]
                    or next(r["et_date"] for r in rows if r["event_id"] == e) >= g["et_date"]
                )
                else c
            )
            for e, c in closes.items()
        }
        pert = f26.row_lag(g, by_team, moved, presence, t)
        ok &= (pert.term.x_m, pert.term.x_t) == (base_lag.term.x_m, base_lag.term.x_t)
        if base_lag.admitted and any(closes.get(e) for e in base_lag.admitted):
            e0 = base_lag.admitted[0]
            ctrl = {**closes, e0: _shift(closes[e0], 7.0)} if e0 in closes else closes
            if e0 in closes:
                controlled += 1
                moved_ctrl = f26.row_lag(g, by_team, ctrl, presence, t)
                ok &= (moved_ctrl.term.x_m, moved_ctrl.term.x_t) != (base_lag.term.x_m, base_lag.term.x_t)
    return bool(ok and controlled > 0)


def test_own_line_and_later_close_invariance_on_2024(season2024: Any) -> None:
    assert len(season2024[2]) >= 15
    assert invariance_holds(season2024)


def test_leaky_admission_is_detected(season2024: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def leaky(t: Any) -> Any:  # mutant: <= on the ET date and the game itself is not excluded
        return lambda h, g: h["season"] == g["season"] and h["et_date"] <= g["et_date"]

    monkeypatch.setattr(f26, "admit_at", leaky)
    assert not invariance_holds(season2024)


# ================================================================================================ the model
def test_fable_projection_by_hand() -> None:
    m, t = f26.fable_projection(2.0, 50.0, 1.0, 4.0, 3.0, COEFS, f26.FULL)
    assert m == pytest.approx(2.0 + 0.1 + 0.2 * 2.0 + 0.3 * 3.0 + 0.4 * 1.0) and t == pytest.approx(
        50.0 + 0.5 * 4.0
    )
    assert f26.fable_projection(2.0, 50.0, 1.0, 4.0, None, COEFS, f26.NO_V5_MARGIN_BASE) == (2.0, 52.0)
    assert f26.fable_projection(2.0, 50.0, 1.0, 4.0, 3.0, COEFS, f26.LAG_GAP_BASE) == (2.0, 50.0)
    assert f26.fable_projection(2.0, 50.0, 1.0, 4.0, None, COEFS, f26.FULL, "I1") == (2.6, 52.0)


def test_fable_for_row_statuses() -> None:
    rows, closes, presence = lag_world()
    by_id, by_team = world(rows)
    row = pick("p1", "T", mu_m=0.5, mu_t=49.0)
    full = f26.fable_for_row(row, by_id, by_team, closes, presence, {"T": {"raw_margin": 1.0}}, COEFS)
    assert full["status"] == f26.FULL and full["lag_admitted_ids"] == ["g1", "g2"]
    nov5 = f26.fable_for_row(row, by_id, by_team, closes, presence, {}, COEFS)
    assert nov5["status"] == f26.NO_V5_MARGIN_BASE and nov5["fable_margin"] == 0.5
    assert nov5["fable_total"] == pytest.approx(49.0 + 0.5 * nov5["x_t"])
    unmapped = pick("p2", "T", mapped=False)
    assert (
        f26.fable_for_row(unmapped, by_id, by_team, closes, presence, {}, COEFS)["status"]
        == f26.NO_BASE_PREDICTION
    )
    assert f26.fable_row_copy(unmapped, by_id, by_team, closes, presence, {}, COEFS)["p_nopush"] is None
    gone = pick("p3", "nope")
    assert (
        f26.fable_for_row(gone, by_id, by_team, closes, presence, {}, COEFS)["status"]
        == f26.NO_BASE_PREDICTION
    )


def test_pick_probability_parity_on_the_pinned_picks() -> None:
    rows = nf_cmpread.load_pick_rows()
    diffs = [
        abs(
            f26.pick_probability(r["market"], r["frame_selection"], r["line"], r["mu_margin"], r["mu_total"])
            - r["p_nopush"]
        )
        for r in rows
        if r.get("mapped") and r.get("p_nopush") is not None
    ]
    assert len(diffs) == 2360 and max(diffs) <= 1e-12


def test_integer_line_push_mass_is_removed() -> None:
    mu, line = 3.0, -3.0  # home must win by more than 3; a margin of exactly 3 is a push
    s = f26.SCALE_MARGIN

    def cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    pm = {k: cdf((k + 0.5 - mu) / s) - cdf((k - 0.5 - mu) / s) for k in range(-100, 101)}
    pm[0] = 0.0
    z = sum(pm.values())
    win = sum(v for k, v in pm.items() if k + line > 1e-9) / z
    push = pm[3] / z
    assert push > 0.01
    assert f26.pick_probability("spread", "home", line, mu, 50.0) == pytest.approx(
        win / (1.0 - push), abs=1e-12
    )
    assert f26.pick_probability("spread", "home", line, mu, 50.0) > win


def test_close_and_v5_parity_le_2024() -> None:
    if not forward_core.ESPN_LINES[0].exists() or not nf_fable.TABLE.exists():
        pytest.skip("local data files missing")
    t24 = [r for r in nf_fable.read_table() if r["season"] == 2024]
    fwd, _ = forward_core.forward_closes({r["event_id"]: {"start_utc": r["kickoff_utc"]} for r in t24})
    ref = nf_fable._parse_closes({2024})
    assert set(ref) == set(fwd)
    assert all(
        fwd[e]["hsl"] == c.home_spread_line and fwd[e]["total"] == c.total_line for e, c in ref.items()
    )
    mine, _ = f26._parse_v5(range(2018, 2025), nf_cmpread.REPLAY)
    theirs, _ = nf_fable.load_v5_raw(range(2018, 2025), None)
    assert mine == theirs and all(not nf_common.OUTCOME_KEYS.intersection(r) for r in mine.values())


# ================================================================================================ projection loader, field map
def test_projection_sql_is_outcome_free() -> None:
    f26.assert_projection_sql_outcome_free(f26.projection_sql())
    for bad in (
        "SELECT result FROM ledger_records",
        "SELECT pnl_units FROM ledger_records",
        "SELECT settled_at_utc FROM ledger_records",
        "SELECT json_extract(feature_payload_json, '$.closing_line') FROM ledger_records",
        "SELECT json_extract(feature_payload_json, '$.features.home_score_x') FROM ledger_records",
        "SELECT feature_payload_json FROM ledger_records",
        "SELECT json_extract(decision_payload_json, '$.features.projected_total') FROM ledger_records",
    ):
        with pytest.raises(nf_compare.OutcomeSelectError):
            f26.assert_projection_sql_outcome_free(bad)


def test_projection_loader_on_a_tmp_ledger(tmp_path: Path) -> None:
    db = tmp_path / "ledgers.db"
    con = sqlite3.connect(db)
    con.execute(nf_cmpread.SCHEMA_SQL)
    payload = json.dumps(
        {
            "model_input_snapshot": {"inference_inputs": {"mu_home": 30.0, "mu_away": 24.0}},
            "features": {"x": 1},
        }
    )
    con.execute(
        "INSERT INTO ledger_records (pick_id, ledger_tier, sport, event_start_utc, model_id, status, result, pnl_units, created_at_utc, "
        "feature_payload_json) VALUES ('a','flat','ncaaf','2026-10-01T00:00Z','m','settled','win',0.9,'2026-10-01T00:00Z',?)",
        (payload,),
    )
    con.execute(
        "INSERT INTO ledger_records (pick_id, ledger_tier, sport, event_start_utc, model_id, status, result, pnl_units, created_at_utc) "
        "VALUES ('b','flat','ncaaf','2026-10-01T00:00Z','m','settled','loss',-1.0,'2026-10-01T00:00Z')"
    )
    con.commit()
    con.close()
    rows, bad = f26.read_projection_rows(db, {"flat|a", "flat|b"})
    assert bad == 0 and [r["key"] for r in rows] == ["flat|a", "flat|b"]
    assert not nf_common.OUTCOME_KEYS.intersection(rows[0])
    assert (
        rows[0]["served_margin_ledger_orientation"],
        rows[0]["served_total"],
        rows[0]["served_source"],
    ) == (6.0, 54.0, "inference_inputs")
    assert rows[1]["served_source"] == "none"
    guarded = nf_compare.connect_ledger_outcome_free(db)
    with pytest.raises(sqlite3.DatabaseError):  # a mutant SELECT that adds result is denied by the authorizer
        guarded.execute("SELECT result FROM ledger_records").fetchall()
    guarded.close()


def test_field_map_and_orientation() -> None:
    assert f26.served_from_values(
        {"mu_home": 30.0, "mu_away": 20.0, "calibrated_margin_home": 1.0, "calibrated_total": 2.0}
    ) == (10.0, 50.0, "inference_inputs")
    assert f26.served_from_values(
        {
            "calibrated_margin_home": 3.0,
            "calibrated_total": 44.0,
            "projected_margin_home": 1.0,
            "projected_total": 2.0,
        }
    ) == (3.0, 44.0, "calibrated")
    assert f26.served_from_values({"projected_margin_home": -2.0, "projected_total": 41.0}) == (
        -2.0,
        41.0,
        "projected",
    )
    assert f26.served_from_values({}) == (None, None, "none")
    assert f26.served_from_values({"mu_home": 30.0}) == (None, None, "none")
    proj = {"served_margin_ledger_orientation": 4.0, "served_total": 50.0}
    assert f26.production_served(proj, {"orientation": "agree"}) == (4.0, 50.0)
    assert f26.production_served(proj, {"orientation": "reversed"}) == (-4.0, 50.0)
    assert f26.production_served({"served_margin_ledger_orientation": None, "served_total": None}, {}) is None
    assert f26.production_served(None, {}) is None


def test_as_logged_accuracy_takes_the_projection_from_a_non_dedup_row() -> None:
    rows, closes, presence = lag_world()
    by_id, by_team = world(rows)
    v6 = pick("v6", "T", model="cfb-structural-v6.2", created="2026-10-15T10:00:00Z", mu_m=0.0, mu_t=50.0)
    v5 = pick(
        "v5",
        "T",
        model="cfb-structural-v5",
        created="2026-10-15T11:00:00Z",
        market="total",
        sel="over",
        line=50.5,
        mu_m=0.0,
        mu_t=50.0,
    )
    projections = {
        "flat|v6": {"served_margin_ledger_orientation": None, "served_total": None},
        "flat|v5": {"served_margin_ledger_orientation": 2.0, "served_total": 48.0},
    }
    out = f26.as_logged_accuracy(
        [v6, v5],
        {"T"},
        projections,
        {"T": (5, 55)},
        by_id,
        by_team,
        closes,
        presence,
        {"T": {"raw_margin": 1.0}},
        COEFS,
        ("flat",),
    )
    assert out["n"] == 1 and out["by_source_model"] == {"cfb-structural-v5": 1}
    assert out["margin"]["production_mae"] == 3.0
    none = f26.as_logged_accuracy(
        [v6], {"T", "zz"}, projections, {"T": (5, 55)}, by_id, by_team, closes, presence, {}, COEFS, ("flat",)
    )
    assert none["n"] == 0 and none["excluded"] == {"no_logged_projection": 1, "not_final": 1}


# ================================================================================================ decisions, bootstrap, rules
def fable_pick(p: float, *, ask: float = 0.5, opp: float | None = 0.5, **kw: Any) -> dict[str, Any]:
    r = pick("x", kw.pop("eid", "e"), ask=ask, opp_ask=opp, **kw)
    r["p_nopush"] = p
    return r


def test_decisions_follow_the_261128_rule() -> None:
    assert nf_cmpread.decide(fable_pick(0.56), 0.05)["side"] == "same"
    assert nf_cmpread.decide(fable_pick(0.54), 0.05)["side"] == "pass"
    assert nf_cmpread.decide(fable_pick(0.40, opp=0.50), 0.05)["side"] == "opp"
    assert nf_cmpread.decide(fable_pick(0.48, opp=0.50), 0.05)["side"] == "pass"
    assert nf_cmpread.decide(fable_pick(0.40, opp=None), 0.0)["side"] == "opp_no_price"
    unmapped = f26.fable_row_copy(pick("u", "T", mapped=False), {}, {}, {}, {}, {}, COEFS)
    assert nf_cmpread.decide(unmapped, 0.0)["side"] == "no_prediction"


def wr_rows() -> list[dict[str, Any]]:
    out = []
    spec = [
        ("a", 0.6, "win"),
        ("b", 0.6, "loss"),
        ("c", 0.6, "win"),
        ("d", 0.4, "loss"),
        ("e", 0.4, "win"),
        ("f", 0.7, "loss"),
    ]
    for eid, p, res in spec:
        out.append(fable_pick(p, eid=eid, result=res, opp=0.5))
    return out


def test_winrate_diff_is_deterministic_and_matches_the_direct_difference() -> None:
    rows = wr_rows()
    a = f26.boot_winrate_diff(rows, 0.0)
    f26.boot_winrate_diff(rows[:3], 0.0)  # a call in between never moves a fresh rng(0)
    b = f26.boot_winrate_diff(rows, 0.0)
    assert a == b
    # production: wins a, c, e of 6 decided = 3 W 3 L; Fable: a (same, win), b (same, loss), c (same, win), d (opp, complement of loss = win),
    # e (opp, complement of win = loss), f (same, loss) = 3 W 3 L
    assert a["production_wl"] == [3, 3] and a["fable_wl"] == [3, 3] and a["point"] == pytest.approx(0.0)
    rows2 = [dict(r) for r in rows]
    rows2[5] = fable_pick(0.4, eid="f", result="loss", opp=0.5)  # f becomes opp: complement of loss = win
    c = f26.boot_winrate_diff(rows2, 0.0)
    assert c["fable_wl"] == [4, 2] and c["point"] == pytest.approx(4 / 6 - 3 / 6)


def reference_winrate_boot(rows: list[dict[str, Any]], thr: float) -> tuple[float, float]:
    """An independent hand bootstrap: whole games resampled, the same rng stream."""
    per: dict[str, list[int]] = {}
    for r in rows:
        d = nf_cmpread.decide(r, thr)
        if d["side"] in ("no_prediction", "opp_no_price"):
            continue
        pw = int(r["result"] == "win")
        pd = int(r["result"] != "push")
        fw = fd = 0
        if d["side"] != "pass":
            res = nf_cmpread.bet_result(r, d)
            fw, fd = int(res == "win"), int(res != "push")
        acc = per.setdefault(r["event_id"], [0, 0, 0, 0])
        for i, v in enumerate((pw, pd, fw, fd)):
            acc[i] += v
    keys = sorted(per)
    m = np.array([per[k] for k in keys], dtype=float)
    idx = np.random.default_rng(0).integers(0, len(keys), size=(2000, len(keys)))
    s = m[idx].sum(axis=1)
    diff = s[:, 2] / s[:, 3] - s[:, 0] / s[:, 1]
    return float(np.percentile(diff, 5)), float(np.percentile(diff, 95))


def test_winrate_diff_clusters_keep_a_games_rows_together() -> None:
    rows = wr_rows()
    twin = fable_pick(
        0.6, eid="a", result="win", market="total", sel="over", line=50.5
    )  # a second row of game a, same cluster
    rows.append(twin)
    out = f26.boot_winrate_diff(rows, 0.0)
    assert out["n_clusters"] == 6 and out["rows"] == 7
    lo, hi = reference_winrate_boot(rows, 0.0)
    assert (out["lo"], out["hi"]) == (pytest.approx(lo), pytest.approx(hi))


def test_kill_rule_and_confirmation() -> None:
    assert f26.kill_rule([0.01, 0.2], [0.02, 0.5])["label"] == f26.BEATS
    k = f26.kill_rule([-0.1, 0.2], [0.02, 0.5])
    assert k["label"] == f26.NOT_SHOWN and k["components"] == {
        "paired_pnl_thr0": "not distinguishable",
        "margin_mae_gain": "better",
    }
    assert f26.kill_rule([-0.3, -0.01], [0.02, 0.5])["components"]["paired_pnl_thr0"] == "worse"
    assert f26.kill_rule([0.01, 0.2], [0.0, 0.5])["label"] == f26.NOT_SHOWN
    assert f26.kill_rule(None, [0.02, 0.5])["label"] == f26.NOT_EVALUATED
    assert f26.kill_rule([0.01, 0.2], None)["label"] == f26.NOT_EVALUATED
    c = f26.confirmation(
        {
            "I12M": {"ci90_by_game": [0.0, 0.3], "point": 0.1, "n": 5},
            "I1T": {"ci90_by_game": [0.01, 0.3], "point": 0.1, "n": 5},
        }
    )
    assert c["I12M"]["label"] == "NOT CONFIRMED" and c["I1T"]["label"] == "CONFIRMED"
    assert f26.confirmation({})["I12M"]["label"] == f26.NOT_EVALUATED


def test_rules_text_reviewed_by_code() -> None:
    assert pin.rules_failures(pin.RULES_VERBATIM_2026) == []
    assert pin.rules_failures("nothing here")
    assert pin.rules_failures(pin.RULES_VERBATIM_2026 + "\nA line of -110 appears here to be caught.")


# ================================================================================================ csv and renderer
def synthetic_fable_rows() -> list[dict[str, Any]]:
    rows, closes, presence = lag_world()
    by_id, by_team = world(rows)
    src = [
        pick("a", "T", sel="home", result="win", mu_m=6.0),
        pick("b", "T", market="total", sel="over", line=50.5, result="loss", mu_t=44.0),
        pick("c", "T", market="moneyline", sel="home", result="loss", mu_m=-3.0, opp_ask=None),
        pick("d", "T", mapped=False),
    ]
    for r in src:
        r["created_at_utc"] = f"2026-10-15T1{len(r['pick_id'])}:00:00Z"
    return [
        f26.fable_row_copy(r, by_id, by_team, closes, presence, {"T": {"raw_margin": 2.0}}, COEFS)
        for r in src
    ]


def test_game_by_game_flags_and_csv(tmp_path: Path) -> None:
    gbg = f26.game_by_game(synthetic_fable_rows(), {"T": {"home_name": "Alpha", "away_name": "Beta"}})
    assert len(gbg) == 4 and all(set(g) >= set(f26.GBG_COLUMNS) for g in gbg)
    flags = {g["market"] + g["prod_selection"]: g["flag_t0"] for g in gbg}
    assert set(flags.values()) <= set(f26.FLAGS)
    assert any(g["flag_t0"] == "NO_PREDICTION" for g in gbg)
    assert [g for g in gbg if g["fable_side_t0"] == "opp_no_price"] == [] or all(
        g["fable_pnl_u_t0"] is None for g in gbg if g["fable_side_t0"] == "opp_no_price"
    )
    path = tmp_path / "g.csv"
    report.write_csv(gbg, path)
    rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 4 and list(rows[0]) == list(f26.GBG_COLUMNS)
    assert b"\r" not in path.read_bytes()
    dis = f26.disagreement_breakdown(gbg)
    assert set(dis) == {"0.000", "0.035", "0.050"} and "ALL|AGREE" in dis["0.000"]
    assert sum(dis["0.000"][f"ALL|{f}"]["rows"] for f in f26.FLAGS) == 4


def test_render_on_an_empty_result_is_not_evaluated_everywhere() -> None:
    text = report.render({}, label="EMPTY")
    for n, title in enumerate(report.SECTIONS, 1):
        assert f"## {n}. {title}" in text
    assert text.count(report.NOT_EVALUATED) >= 14


def test_check_flags_missing_sections_rows_and_american_odds(tmp_path: Path) -> None:
    md = tmp_path / "r.md"
    csvp = tmp_path / "g.csv"
    csvp.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    md.write_text("## 1. Verdict and tripwires\n", encoding="utf-8")
    fails = report.check(md, csv_path=csvp, expected_rows=5)
    assert any("missing section 2" in f for f in fails) and any("2 rows" in f for f in fails)
    full = "\n".join(f"## {n}. {t}" for n, t in enumerate(report.SECTIONS, 1)) + "\nthe price was -110 here\n"
    md.write_text(full, encoding="utf-8")
    assert any("price token" in f for f in report.check(md, csv_path=csvp, expected_rows=2))
    md.write_text(full.replace("-110", "52 cents"), encoding="utf-8")
    assert report.check(md, csv_path=csvp, expected_rows=2) == []
    csvp.write_text("a\n+120\n", encoding="utf-8")
    assert any(f.startswith("csv:") for f in report.check(md, csv_path=csvp, expected_rows=1))


# ================================================================================================ cmd_read ordering
class Order:
    def __init__(self) -> None:
        self.calls: list[str] = []


@pytest.fixture
def read_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, token: Any) -> tuple[Order, Path]:
    order = Order()
    log = tmp_path / "read_log.jsonl"
    log.write_text(
        '{"season_set": "sealed_2025_2026"}\n{"season_set": "fable_ideas_2025_261129"}\n', encoding="utf-8"
    )
    monkeypatch.setattr(pin, "READ_LOG", log)
    monkeypatch.setattr(pin, "RESULT", tmp_path / "result.json")
    monkeypatch.setattr(pin, "REPORT", tmp_path / "report.md")
    monkeypatch.setattr(pin, "pin_failures", lambda **k: order.calls.append("pin") or [])
    monkeypatch.setattr(pin, "issue_token", lambda: order.calls.append("token") or token)
    monkeypatch.setattr(pin, "head", lambda: "headsha")
    monkeypatch.setattr(pin, "cheap_gates", lambda ctx: order.calls.append("gates") or [])
    monkeypatch.setattr(pin, "dry_select", lambda ctx: order.calls.append("dry") or {"found": 1})
    monkeypatch.setattr(pin, "read_json", lambda p: {"outcome_free_counts": {}})
    ctx = SimpleNamespace(coefs=COEFS)
    monkeypatch.setattr(f26, "build_ctx", lambda *a, **k: order.calls.append("ctx") or ctx)
    return order, log


def test_read_refuses_on_a_pin_failure_with_the_log_unchanged(
    read_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    order, log = read_env
    before = log.read_bytes()
    monkeypatch.setattr(pin, "pin_failures", lambda **k: ["boom"])
    assert pin.cmd_read(None) == 1  # type: ignore[arg-type]
    assert log.read_bytes() == before and order.calls == []


@pytest.mark.parametrize("failing", ["ctx", "gates", "dry"])
def test_read_refuses_before_the_claim_on_an_ungated_failure(
    read_env: Any, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    _order, log = read_env
    before = log.read_bytes()

    def boom(*a: Any, **k: Any) -> Any:
        raise MemoryError("simulated")

    if failing == "ctx":
        monkeypatch.setattr(f26, "build_ctx", boom)
    elif failing == "gates":
        monkeypatch.setattr(pin, "cheap_gates", lambda ctx: ["parity failed"])
    else:
        monkeypatch.setattr(pin, "dry_select", boom)
    assert pin.cmd_read(None) == 1  # type: ignore[arg-type]
    assert log.read_bytes() == before


def test_read_claims_after_every_ungated_load_and_before_any_gated_one(
    read_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    order, log = read_env
    real_claim = pin.claim_read

    def spy_claim(*a: Any, **k: Any) -> None:
        order.calls.append("claim")
        real_claim(*a, **k)

    def fake_blocks(
        ctx: Any, loaders: Any, checkpoint: Any, *, label: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        order.calls.append("blocks")
        assert isinstance(loaders.unlock, f26.Fable26Unlock)
        f26.guard_2026([2026], loaders.unlock)
        result["verdict"] = None
        return result

    monkeypatch.setattr(pin, "claim_read", spy_claim)
    monkeypatch.setattr(f26, "run_blocks", fake_blocks)
    assert pin.cmd_read(None) == 0  # type: ignore[arg-type]
    assert order.calls == ["pin", "token", "ctx", "gates", "dry", "claim", "blocks"]
    assert [r["season_set"] for r in pin.read_log_rows(log)] == [
        "sealed_2025_2026",
        "fable_ideas_2025_261129",
        f26.SEASON_SET,
    ]
    assert pin.cmd_read(None) == 1  # type: ignore[arg-type]  # a second read is refused
    assert len(pin.read_log_rows(log)) == 3


def test_a_block_failure_after_the_claim_is_recorded_and_never_retried() -> None:
    saved: list[list[str]] = []

    class Boom:
        unlock = None

        def ledger_outcomes(self, db: Any, keys: Any) -> Any:
            raise OSError("ledger vanished")

        def closes(self, base_rows: Any) -> Any:
            raise MemoryError("simulated")

    ctx = f26.Ctx(
        pick_rows=[],
        base_rows=[],
        base_rows_2025=[],
        pred_rows=[],
        frame=None,
        final_2026=set(),
        presence={},
        v5_ids=set(),
        projections={},
        schedule={},
        coefs=COEFS,
        ledger_db=Path("x.db"),
    )
    res = f26.run_blocks(ctx, Boom(), lambda r: saved.append(list(r["blocks_done"])), label="T")
    assert set(res["errors"]) >= {"B1", "B2"} and res["blocks_done"] == [f"B{i}" for i in range(1, 11)]
    assert (
        len(saved) >= 10 and saved[0] == ["B1"] and saved[1] == ["B1", "B2"]
    )  # a checkpoint after EVERY block
    assert "an earlier block failed" in res["errors"]["B3"]
    assert res["verdict"]["label"] == f26.NOT_EVALUATED


# ================================================================================================ the positive path
def build_world(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> f26.Ctx:
    """Synthetic 2025 and 2026 seasons on eight teams, with every data-file path redirected to tmp files, so the REAL gated
    loaders and blocks B1 to B10 run end to end on data this test owns."""
    rng = np.random.default_rng(7)
    teams = [str(i) for i in range(1, 9)]
    dates26 = ["2026-10-01", "2026-10-08", "2026-10-15", "2026-10-22", "2026-10-29"]
    dates25 = ["2025-10-02", "2025-10-09", "2025-10-16", "2025-10-23"]
    games: list[SimpleNamespace] = []
    bases: dict[int, list[dict[str, Any]]] = {2025: [], 2026: []}
    for season, dates in ((2025, dates25), (2026, dates26)):
        for i, d in enumerate(dates):
            order = teams[i % 8 :] + teams[: i % 8]
            for j in range(4):
                eid = f"{season % 100}{i}{j}"
                h, a = order[2 * j], order[2 * j + 1]
                b = base(eid, d, h, a, float(rng.normal(0, 6)), float(52 + rng.normal(0, 4)))
                b["season"] = season
                bases[season].append(b)
                games.append(SimpleNamespace(
                    event_id=eid, season=season, final=True, in_universe=True, home_score=int(rng.integers(10, 45)),
                    away_score=int(rng.integers(7, 40)), kickoff=nf_common.utc_dt(b["kickoff_utc"]), et=d,
                ))  # fmt: skip
    fit24 = [  # 2024 games exist only to fit the v5.2 reconstruction's walk-forward linear maps for 2025
        SimpleNamespace(event_id=f"24{k}", season=2024, final=True, in_universe=True, home_score=int(rng.integers(10, 45)),
                        away_score=int(rng.integers(7, 40)), kickoff=nf_common.utc_dt("2024-10-05T19:00:00Z"), et="2024-10-05")
        for k in range(12)
    ]  # fmt: skip
    games += fit24
    frame = SimpleNamespace(games=games, by_id={g.event_id: g for g in games})
    closes_f, empty_f, replay_f, lab_f = (
        tmp / n for n in ("closes.jsonl", "empty.jsonl", "replay.jsonl", "lab.jsonl")
    )
    empty_f.write_text("", encoding="utf-8")
    with closes_f.open("w", encoding="utf-8") as fh:
        for b in bases[2026]:
            if (
                b["et_date"] <= "2026-10-15"
            ):  # closes end after the third date: later games have no close (the real gap)
                fetched = nf_common.utc_dt(b["kickoff_utc"]).isoformat().replace("+00:00", "Z")
                fh.write(json.dumps({"event_id": b["event_id"], "season_year": 2026, "fetched_at_utc": "2026-10-20T00:00:00Z", "kick": fetched,
                                     "selected": {"home_spread_line": -b["mu_margin"] + float(rng.normal(0, 2)), "total_line": b["mu_total"] + float(rng.normal(0, 2))}}) + "\n")  # fmt: skip
    with replay_f.open("w", encoding="utf-8") as fh, lab_f.open("w", encoding="utf-8") as lab:
        for g in fit24:
            fh.write(
                json.dumps(
                    {
                        "event_id": g.event_id,
                        "season": 2024,
                        "raw_margin": float(rng.normal(0, 8)),
                        "raw_total": float(52 + rng.normal(0, 5)),
                    }
                )
                + "\n"
            )
        for season in (2025, 2026):
            for b in bases[season]:
                if season == 2026 and b["et_date"] >= "2026-10-22":
                    continue  # v5 ends before the last date
                row = {"event_id": b["event_id"], "season": season, "raw_margin": b["mu_margin"] + float(rng.normal(0, 3)), "raw_total": b["mu_total"], "margin": 3, "total": 51}  # fmt: skip
                fh.write(json.dumps(row) + "\n")
        for b in bases[2025]:
            lab.write(json.dumps({"event_id": b["event_id"], "season_year": 2025, "fetched_at_utc": "2025-12-01T00:00:00Z",
                                  "selected": {"home_spread_line": -b["mu_margin"] + float(rng.normal(0, 2)), "total_line": b["mu_total"] + float(rng.normal(0, 2))}}) + "\n")  # fmt: skip
    monkeypatch.setattr(forward_core, "ESPN_LINES", (closes_f, empty_f))
    monkeypatch.setattr(nf_cmpread, "REPLAY", replay_f)
    monkeypatch.setattr(nf_fable, "REPLAY", replay_f)
    monkeypatch.setattr(nf_fable, "LINES", lab_f)
    picks: list[dict[str, Any]] = []
    projections: dict[str, dict[str, Any]] = {}
    models = ["cfb-structural-v5", "cfb-structural-v6.2", "cfb-structural-v4"]
    for n, b in enumerate(b for b in bases[2026] if b["et_date"] >= "2026-10-08"):
        for m, (market, sel, line) in enumerate(
            (("spread", "home", -2.5), ("total", "over", 52.5), ("moneyline", "home", None))
        ):
            r = pick(f"p{n}{m}", b["event_id"], market=market, sel=sel, line=line, model=models[(n + m) % 3], mu_m=b["mu_margin"], mu_t=b["mu_total"],
                     created=f"{b['et_date']}T1{m}:00:00Z", t_row=f"{b['et_date']}T09:00:00Z", result=["win", "loss", "push"][int(rng.integers(0, 3))] if m == 0 else ["win", "loss"][int(rng.integers(0, 2))],
                     opp_ask=0.5 if (n + m) % 2 else None, date=b["et_date"], ask=float(rng.choice([0.45, 0.5, 0.55])))  # fmt: skip
            r["pnl_units"] = (
                0.0
                if r["result"] == "push"
                else (r["units"] * (1 / r["ask"] - 1) if r["result"] == "win" else -r["units"])
            )
            picks.append(r)
            if r["model_id"] != "cfb-structural-v6.2":
                projections[r["key"]] = {
                    "served_margin_ledger_orientation": b["mu_margin"] + 1.0,
                    "served_total": b["mu_total"] - 1.0,
                    "served_source": "inference_inputs",
                }
            else:
                projections[r["key"]] = {
                    "served_margin_ledger_orientation": None,
                    "served_total": None,
                    "served_source": "none",
                }
    db = tmp / "ledger.db"
    nf_cmpread.synthetic_ledger(db, picks)
    base26 = bases[2026]
    pred_rows = [
        {"season": s, "event_id": b["event_id"], "no_call": None, "game_class": b["game_class"], "min_gp": b["min_gp"], "week": b["week"], "postseason": False, "et_date": b["et_date"]}
        for s in (2025, 2026) for b in bases[s]
    ]  # fmt: skip
    return f26.Ctx(
        pick_rows=picks, base_rows=base26, base_rows_2025=bases[2025], pred_rows=pred_rows, frame=frame,
        final_2026={b["event_id"] for b in base26}, presence=f26.close_presence(base26), v5_ids=f26.v5_presence(2026),
        projections=projections, schedule={}, coefs=COEFS, ledger_db=db, csv_path=tmp / "gbg.csv",
    )  # fmt: skip


def test_blocks_b1_to_b10_run_end_to_end_with_the_real_gated_loaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: Any
) -> None:
    ctx = build_world(tmp_path, monkeypatch)
    unlock = claimed(tmp_path, token)
    saved: list[str] = []
    res = f26.run_blocks(
        ctx,
        f26.GatedLoaders(unlock),
        lambda r: saved.append(json.dumps(nf_fable.result_json(r))),
        label="READ",
    )
    assert len(saved) == 11  # a checkpoint after each of the ten blocks, then the final one
    failed = {k: v for k, v in res["errors"].items()}
    assert not failed, failed
    assert res["seasons_read"] == [2025, 2026] and res["blocks_done"] == [f"B{i}" for i in range(1, 11)]
    n = res["cohort"]["dedup_rows"]
    assert n == len([r for r in ctx.pick_rows]) and sum(res["fallback_counts"].values()) == n
    assert (
        res["fallback_counts"][f26.LAG_GAP_BASE] > 0
        and res["fallback_counts"][f26.NO_V5_MARGIN_BASE] > 0
        and res["fallback_counts"][f26.FULL] > 0
    )
    assert res["verdict"]["label"] in (f26.BEATS, f26.NOT_SHOWN)
    assert res["confirmation"]["I12M"]["label"] in ("CONFIRMED", "NOT CONFIRMED")
    assert len(res["game_by_game"]) == n and res["csv"]["rows"] == n
    assert len(list(csv.DictReader(ctx.csv_path.read_text(encoding="utf-8").splitlines()))) == n
    assert res["descriptive_2025"]["common_games"] > 0 and "consistency" in res
    assert set(res["cells_fable"]) >= {f26.HEADLINE_CELL}
    text = report.render(
        nf_fable.result_json(res)
        | {"pins": {"addendum_sha256": "a", "spec_sha256": "b", "head": "c"}, "disclosures": ["x"]},
        label="READ",
    )
    assert "NOT EVALUATED (" not in text.split("## 3.")[1].split("## 4.")[0]
    # the same loaders refuse once the claim row is gone: the key names of the claim row and guard_2026 agree
    unlock.read_log_path.write_text("", encoding="utf-8")
    with pytest.raises(SealedError):
        f26.load_v5_raw_2026(unlock)
