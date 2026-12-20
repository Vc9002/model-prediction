"""Tests of the Fable ideas 1 and 2 harness (quick 261129-l0u): the lagged market-gap term against hand-computed numbers, leak,
truncation and parity tests with mutation proofs, the sealed-season and one-read guards, the pin guard and the read ordering.

Run alone: pytest tests/research/test_ncaaf_model_261128_fable.py -o addopts='' -q -rs; synthetic or 2018-2024 data only.
Never with the whole suite. No 2025 or 2026 outcome, close or v5 row is read by any test here (the real-data tests load the
committed 2018-2024 table and filter to season 2024; no test loads the frame).
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "ncaaf_research" / "model_261128"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import nf_common
import nf_fable as fable
import nf_fable_pin as pin
import nf_fable_report as report
import nf_lines
from nf_common import SealedError
from nf_lines import Close

TABLE = fable.TABLE


# ================================================================================================ helpers
def brow(
    eid: str,
    date: str,
    home: str,
    away: str,
    mu_m: float,
    mu_t: float,
    *,
    season: int = 2024,
    kick: str = "19:00:00",
) -> dict[str, Any]:
    return {
        "event_id": eid,
        "season": season,
        "et_date": date,
        "kickoff_utc": f"{date}T{kick}Z",
        "home_id": home,
        "away_id": away,
        "mu_margin": mu_m,
        "mu_total": mu_t,
        "scale_margin": 10.0,
        "min_gp": 1,
        "game_class": "FBS-FBS",
        "week": 1,
        "postseason": False,
    }


def fixture_rows() -> tuple[list[dict[str, Any]], dict[str, Close]]:
    """Four games over three ET dates (kickoff 19:00Z, so kickoff + 5 h precedes 09:00Z of any later ET date)."""
    rows = [
        brow("g1", "2024-09-07", "A", "B", 1.0, 50.0),
        brow("g2", "2024-09-07", "C", "D", 2.0, 51.0),
        brow("g3", "2024-09-14", "B", "C", 4.0, 52.0),
        brow("G", "2024-09-21", "C", "A", 0.0, 53.0),
    ]
    closes = {
        "g1": Close(-3.0, 55.0),  # margin close 3: gap +2 for A (home), -2 for B; total gap +5 for both
        "g3": Close(-7.0, 48.0),  # margin close 7: gap +3 for B (home), -3 for C; total gap -4 for both
        "G": Close(-30.0, 99.0),  # the target's own close, deliberately extreme
    }
    return rows, closes


@pytest.fixture(scope="module")
def table_rows() -> list[dict[str, Any]]:
    if not TABLE.exists():
        pytest.skip("regenerate the training table first: python nf_fable.py table")
    return fable.read_table()


@pytest.fixture(scope="module")
def season2024(
    table_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Close], list[dict[str, Any]]]:
    t24 = [r for r in table_rows if r["season"] == 2024]
    rows = fable.to_base_rows(t24)
    closes = fable.closes_from_table(t24)
    ordered = sorted(rows, key=lambda r: (r["et_date"], r["kickoff_utc"], r["event_id"]))
    return rows, closes, ordered[::45]


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A valid UnlockToken without a clean committed tree: the spec gate is stubbed (the real gate needs git state)."""
    monkeypatch.setattr(nf_common, "_spec_gate", lambda: None)
    return nf_common.UnlockToken("a" * 64, issuer=nf_common.issuer())


def _shift(c: Close, d: float) -> Close:
    return Close(
        None if c.home_spread_line is None else c.home_spread_line + d,
        None if c.total_line is None else c.total_line + d,
    )


# ================================================================================================ the lagged term, by hand
def test_lagged_term_hand_computed() -> None:
    rows, closes = fixture_rows()
    t = fable.lagged_terms(rows, closes)
    g = t["G"]
    # A: one lined margin game (g1, home), gap +2, shrunk 2 * 1/3. C: one lined game (g3, away), gap -3, shrunk -3 * 1/3.
    assert g.n_m_home == 1 and g.n_m_away == 1
    assert abs(g.x_m - (-1.0 - 2.0 / 3.0)) < 1e-12  # s_m(C) - s_m(A): home minus away
    # total: C gap 48 - 52 = -4 (n 1), A gap 55 - 50 = +5 (n 1): (-4 + 5) / 3, home PLUS away
    assert abs(g.x_t - (1.0 / 3.0)) < 1e-12
    # g3: B home had g1 as the AWAY team (sign flipped: -2), C away had no lined game before it (g2 has no close)
    assert abs(t["g3"].x_m - (-2.0 / 3.0)) < 1e-12
    assert t["g3"].n_m_home == 1 and t["g3"].n_m_away == 0
    # the first game of the season and a game with nothing admitted
    assert (t["g1"].x_m, t["g1"].x_t) == (0.0, 0.0)
    # the shrink n / (n + k): two admitted games for one team
    rows2 = [*rows, brow("g4", "2024-09-28", "A", "C", 0.0, 50.0)]
    t2 = fable.lagged_terms(rows2, closes)
    # A: g1 gap +2 and G (A away, margin close 30, mu 0): -30; C: g3 gap -3 and G (home): +30
    assert t2["g4"].n_m_home == 2
    s_a = ((2.0 + (-30.0)) / 2) * 2 / (2 + 2.0)
    s_c = ((-3.0 + 30.0) / 2) * 2 / (2 + 2.0)
    assert abs(t2["g4"].x_m - (s_a - s_c)) < 1e-12


def test_admitted_earlier_rule() -> None:
    g = brow("G", "2024-12-07", "A", "B", 0.0, 50.0)
    assert fable.admitted_earlier(brow("h", "2024-12-01", "A", "C", 0.0, 50.0), g)
    assert not fable.admitted_earlier(g, g)  # never itself
    assert not fable.admitted_earlier(
        brow("h", "2024-12-07", "A", "C", 0.0, 50.0), g
    )  # same ET date is not "before"
    assert not fable.admitted_earlier(brow("h", "2024-12-09", "A", "C", 0.0, 50.0), g)  # later
    assert not fable.admitted_earlier(
        brow("h", "2023-12-01", "A", "C", 0.0, 50.0, season=2023), g
    )  # other season
    # an ET evening game 23:30 EST: ET date 12-06, but kickoff + 5 h = 09:30Z is after 09:00Z of the target's ET date
    late = brow("h", "2024-12-06", "A", "C", 0.0, 50.0)
    late["kickoff_utc"] = "2024-12-07T04:30:00Z"
    assert not fable.admitted_earlier(late, g)
    ok = dict(late, kickoff_utc="2024-12-07T03:30:00Z")  # +5 h = 08:30Z
    assert fable.admitted_earlier(ok, g)
    # the strict date check in isolation: ET date equal but kickoff + 5 h is exactly 09:00Z (EDT midnight), so only "<" excludes it
    sep = brow("G2", "2024-09-07", "A", "B", 0.0, 50.0)
    midnight = dict(brow("h2", "2024-09-07", "A", "C", 0.0, 50.0), kickoff_utc="2024-09-07T04:00:00Z")
    assert not fable.admitted_earlier(midnight, sep)


def test_own_line_invariance() -> None:
    rows, closes = fixture_rows()
    base = fable.lagged_terms(rows, closes)["G"]
    for d in (50.0, -50.0):
        moved = dict(closes, G=_shift(closes["G"], d))
        assert fable.lagged_terms(rows, moved)["G"] == base  # bit-identical
    deleted = {k: v for k, v in closes.items() if k != "G"}
    assert fable.lagged_terms(rows, deleted)["G"] == base


# ================================================================================================ truncation, perturbation, mutation proofs
def leaky_admit(h: Any, g: Any) -> bool:
    """MUTANT 1: <= on the ET date and no exclusion of the game itself (the target's own close enters its own term)."""
    return h["season"] == g["season"] and h["et_date"] <= g["et_date"]


def no_date_check(h: Any, g: Any) -> bool:
    """MUTANT 2: the date check dropped entirely (later closes enter)."""
    return h["event_id"] != g["event_id"] and h["season"] == g["season"]


def assert_lag_invariance(rows: list[Any], closes: dict[str, Close], admit: Any, sample: list[Any]) -> None:
    """The one invariance assertion used on the real rule and on both mutants: x(G) never moves when G's own close, or any
    close on or after G's ET date, is perturbed or deleted, and equals x(G) computed from rows before G's date plus G."""
    base = fable.lagged_terms(rows, closes, admit=admit)
    dates = {r["event_id"]: r["et_date"] for r in rows}
    for g in sample:
        gid = g["event_id"]
        own = closes.get(gid)
        if own is not None:
            for d in (50.0, -50.0):
                got = fable.lagged_terms(rows, dict(closes, **{gid: _shift(own, d)}), admit=admit)[gid]
                assert got == base[gid], f"own-line perturbation moved x for {gid}"
            got = fable.lagged_terms(rows, {k: v for k, v in closes.items() if k != gid}, admit=admit)[gid]
            assert got == base[gid], f"own-line deletion moved x for {gid}"
        later = {k: (_shift(v, 7.0) if dates[k] >= g["et_date"] else v) for k, v in closes.items()}
        got = fable.lagged_terms(rows, later, admit=admit)[gid]
        assert got == base[gid], f"a close on or after the ET date moved x for {gid}"
        truncated = [r for r in rows if r["et_date"] < g["et_date"]] + [g]
        got = fable.lagged_terms(truncated, closes, admit=admit)[gid]
        assert got == base[gid], f"truncating the rows at the ET date moved x for {gid}"


def test_truncation_and_later_closes_invariance_on_2024(season2024: Any) -> None:
    rows, closes, sample = season2024
    assert len(sample) >= 20
    assert_lag_invariance(rows, closes, fable.admitted_earlier, sample)
    # control: perturbing the close of ONE admitted earlier game of G's home team does change x(G)
    base = fable.lagged_terms(rows, closes)
    checked = 0
    for g in sample:
        prior = [
            r
            for r in rows
            if fable.admitted_earlier(r, g)
            and g["home_id"] in (r["home_id"], r["away_id"])
            and r["event_id"] in closes
        ]
        if not prior:
            continue
        h = prior[0]
        moved = dict(closes, **{h["event_id"]: _shift(closes[h["event_id"]], 7.0)})
        got = fable.lagged_terms(rows, moved)[g["event_id"]]
        assert (got.x_m, got.x_t) != (base[g["event_id"]].x_m, base[g["event_id"]].x_t)
        checked += 1
    assert checked >= 10


def test_mutation_leaky_admit_is_detected(season2024: Any) -> None:
    rows, closes, sample = season2024
    assert_lag_invariance(rows, closes, fable.admitted_earlier, sample)  # the real rule passes
    with pytest.raises(AssertionError, match="own-line|ET date|truncating"):
        assert_lag_invariance(
            rows, closes, leaky_admit, sample
        )  # the same assertion fails on the leaky mutant


def test_mutation_no_date_check_is_detected(season2024: Any) -> None:
    rows, closes, sample = season2024
    with pytest.raises(AssertionError, match="on or after the ET date|own-line|truncating"):
        assert_lag_invariance(rows, closes, no_date_check, sample)
    # and directly: a later game's close moves x(G) under the mutant but never under the real rule
    g = sample[len(sample) // 2]
    later = [
        r
        for r in rows
        if r["et_date"] > g["et_date"]
        and r["event_id"] in closes
        and g["home_id"] in (r["home_id"], r["away_id"])
    ]
    if later:
        moved = dict(closes, **{later[0]["event_id"]: _shift(closes[later[0]["event_id"]], 7.0)})
        real_a = fable.lagged_terms(rows, closes)[g["event_id"]]
        real_b = fable.lagged_terms(rows, moved)[g["event_id"]]
        assert real_a == real_b
        mut_a = fable.lagged_terms(rows, closes, admit=no_date_check)[g["event_id"]]
        mut_b = fable.lagged_terms(rows, moved, admit=no_date_check)[g["event_id"]]
        assert mut_a != mut_b


# ================================================================================================ parity
@pytest.mark.needs_data("data/research/ncaaf_lab_261127/inputs/espn_lines.jsonl")
def test_close_parse_parity_with_nf_lines(table_rows: list[dict[str, Any]]) -> None:
    ref, _ = nf_lines.load_closes(2024)
    mine = fable._parse_closes(range(2016, 2025))
    assert mine == ref
    ids24 = {r["event_id"] for r in table_rows if r["season"] == 2024}
    only24 = fable._parse_closes({2024})
    assert ids24 & set(only24)
    assert {k: v for k, v in ref.items() if k in ids24} == {k: v for k, v in only24.items() if k in ids24}
    # the table's own close columns are the same parse
    assert fable.closes_from_table([r for r in table_rows if r["season"] == 2024]) == {
        k: v for k, v in ref.items() if k in ids24
    }


@pytest.mark.needs_data("data/research/ncaaf_lab_261127/inputs/espn_lines.jsonl")
def test_training_path_equals_read_path_2024(table_rows: list[dict[str, Any]]) -> None:
    t24 = [r for r in table_rows if r["season"] == 2024]
    base = fable.to_base_rows(t24)
    train_terms = fable.lagged_terms(base, fable.closes_from_table(t24))
    coefs = {
        a: {"coef": [0.5] if a in ("I1M", "I1T") else [0.1, 0.1, 0.1] + ([0.5] if a == "I12M" else [])}
        for a in fable.ARMS
    }
    coefs["I2M"]["coef"] = [0.1, 0.1, 0.1]
    outcomes = {r["event_id"]: (r["margin"], r["total"]) for r in t24}
    v5 = {r["event_id"]: {"raw_margin": r["v5_raw_margin"]} for r in t24}
    games = fable.compute_games(base, outcomes, fable.load_closes_for([2024], None), v5, coefs, season=2024)
    assert len(games) == len(t24) == len(train_terms)
    for g in games:
        t = train_terms[g.event_id]
        assert (g.x_m, g.x_t) == (t.x_m, t.x_t)  # ==, not approx


# ================================================================================================ sealed seasons
def test_gated_loaders_refuse_2025_without_a_token() -> None:
    with pytest.raises(SealedError):
        fable.load_closes_for([2025], None)
    with pytest.raises(SealedError):
        fable.load_v5_raw([2025], None)
    with pytest.raises(SealedError):
        fable.load_outcomes_2025(None, [], None)
    with pytest.raises(SealedError):
        fable.evaluate([], {}, {}, {}, {}, season=2025, token=None)


def test_2026_is_refused_even_with_a_valid_token(token: Any) -> None:
    with pytest.raises(SealedError, match="2026 stays sealed"):
        fable.load_closes_for([2026], token)
    with pytest.raises(SealedError, match="2026 stays sealed"):
        fable.load_v5_raw([2026], token)
    with pytest.raises(SealedError, match="2026 stays sealed"):
        fable.load_outcomes_2025(None, [], token, season=2026)
    with pytest.raises(SealedError, match="2026 stays sealed"):
        fable.evaluate([], {}, {}, {}, {}, season=2026, token=token)
    with pytest.raises(SealedError, match="2026 stays sealed"):
        fable.guard_2025([2025, 2026], token)
    fable.guard_2025([2025], token)  # a valid token does open 2025
    for bad in (None, True, "2025", 2025.0):
        with pytest.raises(SealedError):
            fable.guard_2025([bad], token)


def test_fit_frozen_refuses_a_2025_row() -> None:
    with pytest.raises(SealedError):
        fable.fit_frozen([{"season": 2025}], {})
    with pytest.raises(SealedError):
        fable.fit_frozen([{"season": 2026}], {})


def test_predictions_loader_drops_other_seasons_before_reading_fields(tmp_path: Path) -> None:
    good = {
        "season": 2025,
        "event_id": 401,
        "et_date": "2025-09-06",
        "kickoff_utc": "2025-09-06T19:00:00Z",
        "home_id": 1,
        "away_id": 2,
        "mu_margin": 3.5,
        "mu_total": 55.0,
        "scale_margin": 14.0,
        "min_gp": 1,
        "game_class": "FBS-FBS",
        "week": 2,
        "postseason": False,
        "no_call": None,
    }
    junk_2026 = {
        "season": 2026,
        "margin": "junk",
        "junk": [1, 2],
    }  # no event_id, an outcome key: would crash if read
    p = tmp_path / "pred.jsonl"
    rows = [
        junk_2026,
        good,
        dict(good, event_id=402, no_call="NO_CALL_X"),
        dict(good, event_id=403, season="2025"),
        {"event_id": 5},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = fable.load_base_predictions_2025(p)
    assert [r["event_id"] for r in out] == ["401"]  # str ids, the 2026 row never read, no_call dropped
    assert out[0]["home_id"] == "1" and out[0]["away_id"] == "2"
    assert not nf_common.OUTCOME_KEYS & set(out[0])


def test_v5_loader_never_copies_outcomes(tmp_path: Path) -> None:
    p = tmp_path / "replay.jsonl"
    rows = [
        {"event_id": 1, "season": 2024, "raw_margin": 3.0, "raw_total": 50.0, "margin": 99, "total": 77},
        {
            "event_id": 2,
            "season": 2024,
            "raw_margin": float("nan"),
            "raw_total": 50.0,
            "margin": 1,
            "total": 2,
        },
        {"event_id": 3, "season": 2025, "raw_margin": 1.0, "raw_total": 1.0, "margin": 1, "total": 2},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    got, skipped = fable.load_v5_raw([2024], None, path=p)
    assert list(got) == ["1"] and skipped == 1
    assert set(got["1"]) == {"event_id", "season", "raw_margin", "raw_total"}


def test_close_parser_skips_other_seasons_before_other_fields(tmp_path: Path) -> None:
    p = tmp_path / "lines.jsonl"
    rows = [
        {
            "event_id": "1",
            "season_year": 2025,
            "selected": "NOT A DICT",
        },  # would raise if the selected object were read
        {"event_id": "2", "season_year": 2024, "selected": {"home_spread_line": -3.0, "total_line": 50.5}},
        {"event_id": "3", "season_year": 2024, "selected": {"home_spread_line": None, "total_line": None}},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert fable._parse_closes({2024}, p) == {"2": Close(-3.0, 50.5)}


# ================================================================================================ one read
def test_claim_read_twice_is_refused_and_existing_rows_are_preserved(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    old = json.dumps({"season_set": "sealed_2025_2026", "a": 1}, sort_keys=True) + "\n"
    log.write_bytes(old.encode())
    pin.claim_read("a" * 64, path=log, spec_sha="s" * 64, head="h", what="w")
    rows = pin.read_log_rows(log)
    assert [r["season_set"] for r in rows] == ["sealed_2025_2026", fable.SEASON_SET]
    assert log.read_bytes().startswith(old.encode())  # the existing row is byte-identical
    with pytest.raises(SealedError):
        pin.claim_read(
            "b" * 64, path=log, spec_sha="t" * 64, head="h2", what="w"
        )  # a different addendum sha buys nothing
    assert len(pin.read_log_rows(log)) == 2


def test_claim_read_repairs_a_missing_trailing_newline(tmp_path: Path) -> None:
    log = tmp_path / "read_log.jsonl"
    log.write_bytes(json.dumps({"season_set": "sealed_2025_2026"}).encode())  # no trailing newline
    pin.claim_read("a" * 64, path=log, spec_sha="s", head="h", what="w")
    assert len(pin.read_log_rows(log)) == 2


# ================================================================================================ pin guard
@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    code = tmp_path / "code"
    code.mkdir()
    for m in (*pin.HARNESS_MODULES, *pin.INFORMATIONAL_MODULES):
        (code / f"{m}.py").write_text(f"# {m}\n", encoding="utf-8")
    table = tmp_path / "table.jsonl"
    fable.write_table([{"season": 2018, "event_id": "1", "x": 1.0}], table)
    model_spec = tmp_path / "model_spec.json"
    nf_common.write_json(model_spec, {"spec": "base"})
    pred = tmp_path / "pred.jsonl"
    pred.write_text(json.dumps({"season": 2025, "event_id": "1"}) + "\n", encoding="utf-8")
    lines = tmp_path / "lines.jsonl"
    lines.write_text("lines\n", encoding="utf-8")
    replay = tmp_path / "replay.jsonl"
    replay.write_text("replay\n", encoding="utf-8")
    for obj, name, val in (
        (pin, "CODE", code),
        (pin, "SPEC", tmp_path / "spec.json"),
        (pin, "SPEC_STAMP", tmp_path / "spec.sha256"),
        (pin, "ADDENDUM", tmp_path / "addendum.json"),
        (pin, "ADDENDUM_STAMP", tmp_path / "addendum.sha256"),
        (fable, "TABLE", table),
        (fable, "MODEL_SPEC", model_spec),
        (fable, "PRED", pred),
        (fable, "LINES", lines),
        (fable, "REPLAY", replay),
        (pin, "BASE_SPEC_SHA", nf_common.canonical_sha256(nf_common.read_json(model_spec))),
    ):
        monkeypatch.setattr(obj, name, val)
    w = SimpleNamespace(code=code, table=table, tmp=tmp_path)

    def pin_all() -> None:
        nf_common.write_json(pin.SPEC, {"id": "spec", "value": 1})
        pin.SPEC_STAMP.write_text(f"{pin.spec_sha()}  spec.json\n", encoding="utf-8")
        add = pin.build_addendum_document(
            spec_sha256=pin.spec_sha(),
            harness=pin.harness_shas(),
            informational=pin.informational_shas(),
            base_spec_sha=pin.BASE_SPEC_SHA,
            predictions_content_sha=pin.predictions_sha(),
            table_content_sha=fable.table_content_sha(fable.TABLE),
            input_files=pin.input_file_shas(),
            head_commit="h",
            split_date="2025-10-04",
            candidate_counts={},
            nf_report_decision={},
        )
        nf_common.write_json(pin.ADDENDUM, add)
        pin.ADDENDUM_STAMP.write_text(f"{pin.addendum_sha()}  addendum.json\n", encoding="utf-8")

    pin_all()
    w.pin_all = pin_all
    return w


def test_pin_failures_empty_on_a_clean_layout(world: SimpleNamespace) -> None:
    assert pin.pin_failures(committed_check=False) == []


def test_pin_failures_detect_a_changed_spec_value(world: SimpleNamespace) -> None:
    nf_common.write_json(pin.SPEC, {"id": "spec", "value": 2})
    fails = pin.pin_failures(committed_check=False)
    assert any("spec differs" in f for f in fails)


def test_pin_failures_detect_a_stamp_mismatch(world: SimpleNamespace) -> None:
    pin.SPEC_STAMP.write_text("0" * 64 + "  spec.json\n", encoding="utf-8")
    assert any("spec differs from its stamp" in f for f in pin.pin_failures(committed_check=False))
    world.pin_all()
    pin.ADDENDUM_STAMP.write_text("1" * 64 + "  a.json\n", encoding="utf-8")
    assert any("addendum differs from its stamp" in f for f in pin.pin_failures(committed_check=False))


def test_pin_failures_detect_a_changed_enforced_module_but_not_the_informational_one(
    world: SimpleNamespace,
) -> None:
    (world.code / "nf_fable_report.py").write_text("# edited informational module\n", encoding="utf-8")
    assert pin.pin_failures(committed_check=False) == []  # recorded, not enforced
    (world.code / "nf_fable.py").write_text("# edited enforced module\n", encoding="utf-8")
    assert any("harness file nf_fable differs" in f for f in pin.pin_failures(committed_check=False))


def test_pin_failures_detect_a_changed_table(world: SimpleNamespace) -> None:
    fable.write_table([{"season": 2018, "event_id": "1", "x": 2.0}], world.table)
    assert any("training table differs" in f for f in pin.pin_failures(committed_check=False))


def test_pin_failures_detect_an_uncommitted_file(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pin, "rel", lambda p: Path(p).name)
    monkeypatch.setattr(pin, "committed_clean", lambda r: r != "spec.json")
    assert pin.pin_failures() == ["spec.json is not committed clean"]


# ================================================================================================ read ordering
@pytest.fixture
def read_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import nf_frame

    calls: list[str] = []
    log = tmp_path / "read_log.jsonl"
    old = json.dumps({"season_set": "sealed_2025_2026"}, sort_keys=True) + "\n"
    log.write_bytes(old.encode())
    spec = tmp_path / "spec.json"
    nf_common.write_json(spec, {"frozen_coefficients": {a: {"coef": [0.0]} for a in fable.ARMS}})
    add = tmp_path / "add.json"
    nf_common.write_json(add, {"season_half_split_date": "2025-10-04"})
    for name, val in (
        ("READ_LOG", log),
        ("SPEC", spec),
        ("ADDENDUM", add),
        ("RESULT", tmp_path / "result.json"),
        ("REPORT", tmp_path / "report.md"),
    ):
        monkeypatch.setattr(pin, name, val)
    good = brow("401", "2025-09-06", "1", "2", 3.5, 55.0, season=2025)
    good["scale_margin"] = 14.0
    claim = pin.claim_read

    def rec(name: str, value: Any = None) -> Any:
        def fn(*a: Any, **k: Any) -> Any:
            calls.append(name)
            return value

        return fn

    monkeypatch.setattr(pin, "pin_failures", lambda **k: calls.append("pin") or [])
    monkeypatch.setattr(
        fable,
        "rehearse_result",
        lambda: (
            calls.append("rehearse")
            or {"matches_fable_2024_row": True, "sealed_refusals_without_token": {"x": True}}
        ),
    )
    monkeypatch.setattr(
        pin, "issue_token", lambda: calls.append("token") or SimpleNamespace(addendum_sha="a" * 64)
    )
    monkeypatch.setattr(pin, "head", lambda: "abc")
    monkeypatch.setattr(pin, "read_stamp", lambda p: "s" * 64)
    monkeypatch.setattr(fable, "load_base_predictions_2025", lambda: calls.append("base") or [good])
    monkeypatch.setattr(nf_frame, "load_frame", rec("frame", object()))
    monkeypatch.setattr(pin, "claim_read", lambda *a, **k: (calls.append("claim"), claim(*a, **k))[1])
    monkeypatch.setattr(fable, "load_outcomes_2025", rec("outcomes", {"401": (3, 60)}))
    monkeypatch.setattr(fable, "load_closes_for", rec("closes", {}))
    monkeypatch.setattr(fable, "load_v5_raw", rec("v5", ({}, 0)))
    res = {
        "tests": {"I1M": {"verdict": "KILLED", "ci90_by_game": [-1.0, 1.0]}},
        "errors": {},
        "seasons_read": [2025],
        "accuracy": {"base": {"all": {"n": 1, "margin_mae": 1.0, "total_mae": 2.0}}},
    }
    monkeypatch.setattr(fable, "evaluate", lambda *a, **k: calls.append("evaluate") or dict(res))
    monkeypatch.setattr(pin, "consistency_check", lambda r: {"equal": True, "ours": {}, "committed": {}})
    monkeypatch.setattr(pin, "render_report", lambda r: "# report\n")
    return SimpleNamespace(calls=calls, log=log, old=old.encode(), tmp=tmp_path)


GATED = ("outcomes", "closes", "v5")


def test_read_refused_on_a_pin_failure_leaves_the_log_untouched(
    read_world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pin, "pin_failures", lambda **k: ["stale"])
    assert pin.cmd_read(None) == 1
    assert read_world.log.read_bytes() == read_world.old
    assert not set(read_world.calls) & {"claim", *GATED, "frame", "base"}


def test_read_refused_on_an_ungated_load_failure_leaves_the_log_untouched(
    read_world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nf_frame

    def boom() -> Any:
        raise MemoryError("low virtual memory")

    monkeypatch.setattr(nf_frame, "load_frame", boom)
    assert pin.cmd_read(None) == 1
    assert read_world.log.read_bytes() == read_world.old
    assert "claim" not in read_world.calls and not set(read_world.calls) & set(GATED)


def test_read_claims_before_every_gated_loader(read_world: SimpleNamespace) -> None:
    assert pin.cmd_read(None) == 0
    c = read_world.calls
    claim = c.index("claim")
    assert (
        c.index("base") < claim and c.index("frame") < claim and c.index("token") < claim
    )  # ungated loads precede the claim
    for g in GATED:
        assert claim < c.index(g)
    assert claim < c.index("evaluate")
    rows = pin.read_log_rows(read_world.log)
    assert [r["season_set"] for r in rows] == ["sealed_2025_2026", fable.SEASON_SET]
    assert read_world.log.read_bytes().startswith(read_world.old)
    assert json.loads((read_world.tmp / "result.json").read_text())["season_set"] == fable.SEASON_SET


def test_read_failure_after_the_claim_is_recorded_and_never_retried(
    read_world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        read_world.calls.append("closes")
        raise RuntimeError("closes file unreadable")

    monkeypatch.setattr(fable, "load_closes_for", boom)
    assert pin.cmd_read(None) == 0
    result = json.loads((read_world.tmp / "result.json").read_text())
    assert "closes file unreadable" in result["errors"]["read"]
    assert read_world.calls.count("closes") == 1 and "evaluate" not in read_world.calls
    assert [r["season_set"] for r in pin.read_log_rows(read_world.log)] == [
        "sealed_2025_2026",
        fable.SEASON_SET,
    ]  # the claim stays
    assert (read_world.tmp / "report.md").exists()
    # a second read is refused before any gated loader runs again
    read_world.calls.clear()
    assert pin.cmd_read(None) == 1
    assert not set(read_world.calls) & set(GATED)
    assert len(pin.read_log_rows(read_world.log)) == 2


# ================================================================================================ statistics and evaluation
def test_verdict_rule() -> None:
    assert fable.verdict(0.01) == "SURVIVES"
    assert fable.verdict(0.0) == "KILLED"
    assert fable.verdict(-0.2) == "KILLED"


def test_boot_by_game_is_deterministic_across_call_order() -> None:
    a = [0.5, -1.0, 2.0, 0.25, 1.5]
    first = fable.boot_by_game(a)
    fable.boot_by_game([9.0, -9.0, 3.0])  # an unrelated call in between
    assert fable.boot_by_game(a) == first
    assert fable.interval(a)["point"] == float(np.mean(a))  # the point is the plain mean
    lo, hi = fable.boot_by_game(a)
    assert lo <= float(np.mean(a)) <= hi


def test_validate_base_rows_catches_a_bad_row() -> None:
    good = brow("1", "2025-09-06", "1", "2", 3.5, 55.0, season=2025)
    good["scale_margin"] = 14.0
    assert fable.validate_base_rows([good]) == []
    assert fable.validate_base_rows([dict(good, scale_margin=0.0)])
    assert fable.validate_base_rows([dict(good, kickoff_utc="not a time")])
    assert fable.validate_base_rows([good, good])  # duplicated event id
    assert fable.validate_base_rows([dict(good, season=2026)])


def _synthetic_season() -> tuple[
    list[dict[str, Any]], dict[str, tuple[float, float]], dict[str, Close], dict[str, dict[str, Any]]
]:
    rng = np.random.default_rng(7)
    teams = [str(i) for i in range(12)]
    rows, outcomes, closes, v5 = [], {}, {}, {}
    n = 0
    for week in range(10):
        day = (date(2024, 9, 7) + timedelta(days=7 * week)).isoformat()
        order = list(rng.permutation(teams))
        for i in range(0, 12, 2):
            n += 1
            eid = f"s{n}"
            mu_m, mu_t = float(rng.normal(0, 8)), float(rng.normal(55, 4))
            rows.append(brow(eid, day, order[i], order[i + 1], mu_m, mu_t))
            outcomes[eid] = (float(rng.normal(mu_m, 14)), float(rng.normal(mu_t, 13)))
            closes[eid] = Close(-(mu_m + float(rng.normal(0, 3))), mu_t + float(rng.normal(0, 3)))
            v5[eid] = {"raw_margin": mu_m + float(rng.normal(0, 3))}
    return rows, outcomes, closes, v5


def test_evaluate_on_a_synthetic_season_is_consistent() -> None:
    rows, outcomes, closes, v5 = _synthetic_season()
    coefs = {
        "I1M": {"coef": [0.5]},
        "I1T": {"coef": [0.4]},
        "I2M": {"coef": [0.1, 0.1, 0.2]},
        "I12M": {"coef": [0.1, 0.1, 0.2, 0.5]},
    }
    res = fable.evaluate(rows, outcomes, closes, v5, coefs, season=2024, token=None)
    assert res["errors"] == {} and res["seasons_read"] == [2024] and set(res["tests"]) == set(fable.ARMS)
    for a, t in res["tests"].items():
        assert t["verdict"] == ("SURVIVES" if t["ci90_by_game"][0] > 0 else "KILLED"), a
        assert abs(t["point"] - (t["base_mae"] - t["idea_mae"])) < 1e-12
    iv = res["idea_verdicts"]
    both = res["tests"]["I1M"]["verdict"] == res["tests"]["I1T"]["verdict"] == "SURVIVES"
    assert iv["idea1"]["verdict"] == ("SURVIVES" if both else "KILLED")
    assert (
        iv["idea2"]["verdict"] == res["tests"]["I2M"]["verdict"]
        and iv["idea12"]["verdict"] == res["tests"]["I12M"]["verdict"]
    )
    # one game by hand: gain of I1M = |y - mu| - |y - (mu + b x)|
    games = fable.compute_games(rows, outcomes, closes, v5, coefs, season=2024)
    g = games[-1]
    assert (
        abs(
            fable.gains_for([g])["I1M"][0][1]
            - (abs(g.margin - g.mu_m) - abs(g.margin - (g.mu_m + 0.5 * g.x_m)))
        )
        < 1e-12
    )
    assert (
        res["accuracy"]["base"]["all"]["n"] == len(rows) and "secondary_record" in res and "tripwire" in res
    )
    # a game without a v5 raw value is excluded from the stack tests and counted
    v5_missing = {k: v for k, v in v5.items() if k != "s1"}
    res2 = fable.evaluate(rows, outcomes, closes, v5_missing, coefs, season=2024, token=None)
    assert res2["tests"]["I2M"]["n"] == len(rows) - 1 and res2["tests"]["I2M"]["n_excluded"] == 1


def test_fit_frozen_is_ols_on_the_residual() -> None:
    rows, outcomes, closes, v5 = _synthetic_season()
    table = [
        {
            "event_id": r["event_id"],
            "season": 2024,
            "mu_m": r["mu_margin"],
            "mu_t": r["mu_total"],
            "margin": outcomes[r["event_id"]][0],
            "total": outcomes[r["event_id"]][1],
            "v5_raw_margin": v5[r["event_id"]]["raw_margin"],
        }
        for r in rows
    ]
    terms = fable.lagged_terms(rows, closes)
    coefs = fable.fit_frozen(table, terms)
    x = np.array([terms[r["event_id"]].x_m for r in table])
    y = np.array([r["margin"] - r["mu_m"] for r in table])
    assert abs(coefs["I1M"]["coef"][0] - float((x * y).sum() / (x * x).sum())) < 1e-9
    assert coefs["I2M"]["n"] == len(table) and len(coefs["I12M"]["coef"]) == 4


# ================================================================================================ spec document and renderer
def test_spec_document_carries_the_open_serving_parity_risk() -> None:
    coefs = {a: {"coef": [0.1], "n": 3, "excluded_no_v5": 0, "fit_seasons": [2018]} for a in fable.ARMS}
    reh = {
        "matches_fable_2024_row": True,
        "tests": {a: {"n": 1, "point": 0.1, "ci90_by_game": [0, 1], "verdict": "KILLED"} for a in fable.ARMS},
        "sealed_refusals_without_token": {},
    }
    doc = pin.build_spec_document(
        coefs=coefs,
        table_manifest={
            "table_content_sha256": "t",
            "counts_by_season": {},
            "rc_mc_equal": True,
            "scratchpad_equal": True,
            "scratchpad_mismatches": 0,
            "id_disagreements": 0,
        },
        reproduction={"all_points_match": True},
        rehearsal=reh,
        base_spec_sha="b",
        predictions_content_sha="p",
        input_shas={"espn_lines": "x", "v5_replay_rows": "y"},
        expected_lines_sha="x",
    )
    sp = doc["line_source"]["serving_parity"]
    assert sp["status"] == "RISK_OPEN_UNTESTED" and sp["text"] == fable.SERVING_PARITY_RISK
    assert doc["line_source"]["train_read_parity"]["status"] == "HOLDS"
    assert doc["inputs"]["espn_lines_equals_model_spec"] is True
    assert "RISK_OPEN_UNTESTED" in json.dumps(
        pin.build_addendum_document(
            spec_sha256="s",
            harness={},
            informational={},
            base_spec_sha="b",
            predictions_content_sha="p",
            table_content_sha="t",
            input_files={},
            head_commit="h",
            split_date="2025-10-04",
            candidate_counts={},
            nf_report_decision={},
        )
    )


def test_renderer_prints_section_7_with_the_risk_and_survives_an_errored_result(tmp_path: Path) -> None:
    text = report.render({"season_set": "SYNTH", "tests": {}, "errors": {}}, label="SYNTHETIC")
    assert (
        "## 7. Leak tests and line-source parity" in text
        and "RISK_OPEN_UNTESTED" in text
        and fable.SERVING_PARITY_RISK in text
    )
    errored = report.render(
        {"season_set": fable.SEASON_SET, "errors": {"read": "RuntimeError: boom"}}, label="READ"
    )
    assert "RuntimeError: boom" in errored and "NOT EVALUATED" in errored
    assert (
        "| SURVIVES" not in errored and "**SURVIVES**" not in errored
    )  # a missing block never prints a pass
    p = tmp_path / "r.md"
    p.write_text(errored, encoding="utf-8")
    assert report.check(p) == []
    p.write_text(errored.replace("## 4. Buckets (descriptive)", "## 4. Buckets"), encoding="utf-8")
    assert any("Buckets" in f for f in report.check(p))
    p.write_text(errored + "\nprice -110 here\n", encoding="utf-8")
    assert report.check(p)


def test_consistency_check_compares_the_base_arm_with_the_committed_2025_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committed = {
        "accuracy": {
            "2025": {
                "metrics": {
                    "new": {"all": {"n": 5, "margin_mae": 12.5, "total_mae": 13.25, "winner_pct": 0.7}}
                }
            },
            "2026": "never accessed",
        }
    }
    path = tmp_path / "result_261128.json"
    nf_common.write_json(path, committed)
    monkeypatch.setattr(pin, "RESULT_261128", path)
    ours = {"accuracy": {"base": {"all": {"n": 5, "margin_mae": 12.5, "total_mae": 13.25}}}}
    assert pin.consistency_check(ours)["equal"] is True
    ours["accuracy"]["base"]["all"]["margin_mae"] = 12.5000001
    got = pin.consistency_check(ours)
    assert got["equal"] is False and got["committed"]["margin_mae"] == 12.5


def test_an_empty_stack_arm_does_not_take_idea_one_down() -> None:
    rows, outcomes, closes, _ = _synthetic_season()
    coefs = {
        "I1M": {"coef": [0.5]},
        "I1T": {"coef": [0.4]},
        "I2M": {"coef": [0.1, 0.1, 0.2]},
        "I12M": {"coef": [0.1, 0.1, 0.2, 0.5]},
    }
    res = fable.evaluate(rows, outcomes, closes, {}, coefs, season=2024, token=None)  # no v5 value at all
    assert set(res["tests"]) == {"I1M", "I1T"} and {"test_I2M", "test_I12M"} <= set(res["errors"])
    assert (
        res["idea_verdicts"]["idea2"]["verdict"] == "NOT EVALUATED"
        and res["idea_verdicts"]["idea12"]["verdict"] == "NOT EVALUATED"
    )
    assert res["idea_verdicts"]["idea1"]["verdict"] in ("SURVIVES", "KILLED")
    text = report.render(
        {**res, "season_set": "SYNTH"}, label="SYNTHETIC"
    )  # the renderer prints the missing arms as NOT EVALUATED
    assert "NOT EVALUATED" in text


def test_candidate_counts_partition_the_rows_and_the_rule_text_is_the_plans() -> None:
    rows = [
        {"et_date": "2025-09-06", "min_gp": 0, "game_class": "FBS-FBS"},
        {"et_date": "2025-10-04", "min_gp": 2, "game_class": "FBS-FCS"},
        {"et_date": "2025-11-01", "min_gp": 7, "game_class": "FBS-FBS"},
    ]
    c = pin.candidate_counts(rows, "2025-10-04")
    assert (
        c["fable_bucket: FBS-FCS"] == 1
        and c["game_class: FBS-FCS"] == 1
        and c["half: H1"] == 2
        and c["half: H2"] == 1
    )
    for family in ("fable_bucket", "half", "early_late", "game_class"):
        assert sum(v for k, v in c.items() if k.startswith(family + ":")) == 3
    assert "idx = rng.integers(0, n, (2000, n))" in pin.RULES_VERBATIM
