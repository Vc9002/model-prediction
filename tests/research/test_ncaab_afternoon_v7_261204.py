"""Synthetic tests for the NCAAB spread v7 afternoon-vs-evening scorer (sealed test A3).

Run on demand: ``pytest tests/research/test_ncaab_afternoon_v7_261204.py -o addopts='' -q``.
Every ledger and runtime root here is a temp directory; the real one is never opened.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import sealed_repo_261204 as sr

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ncaab_research" / "spread_v7_afternoon" / "afternoon.py"
_spec = importlib.util.spec_from_file_location("ncaab_afternoon_v7_under_test", SCRIPT)
af = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = af
_spec.loader.exec_module(af)

ET = ZoneInfo("America/New_York")
DDL = """CREATE TABLE ledger_records (
    pick_id TEXT, ledger_tier TEXT, sport TEXT, model_id TEXT, market_type TEXT, decision TEXT,
    event_id TEXT, event_start_utc TEXT, created_at_utc TEXT, edge REAL, market_probability REAL,
    selection TEXT, line REAL, status TEXT, result TEXT, decision_payload_json TEXT)"""
OUTCOME_WORDS = ("wins", "losses", "pushes", "win_rate", "margin_difference", "pnl", "break_even", "primary_")


def row(pick: str, day: str = "2026-11-28", clock: str = "13:00", result: str = "win", **over) -> dict:
    """One flat spread v7 CALL: home side at -3.5, so a home win by 5 is a win."""
    tip = datetime.fromisoformat(f"{day}T{clock}:00").replace(tzinfo=ET)
    scores = {"win": (75, 70), "loss": (71, 70), "push": (73, 70)}[result]
    line = -3.0 if result == "push" else -3.5
    r = {
        "pick_id": pick,
        "ledger_tier": "flat",
        "sport": "ncaab",
        "model_id": "ncaab-spread-v7",
        "market_type": "spread",
        "decision": "CALL",
        "event_id": f"ev-{pick}",
        "event_start_utc": tip.astimezone(ZoneInfo("UTC")).isoformat(),
        "created_at_utc": (tip - timedelta(hours=3)).astimezone(ZoneInfo("UTC")).isoformat(),
        "edge": 0.07,
        "market_probability": 0.51,
        "selection": "home",
        "line": line,
        "status": "settled",
        "result": result,
    }
    payload = {
        "market_quote_provenance": "archived_two_sided_bbo",
        "market_quote_timestamp_valid": "True",
        "home_team": f"Home {pick}",
        "away_team": f"Away {pick}",
        "home_score": str(scores[0]),
        "away_score": str(scores[1]),
        "model_input_snapshot_json": json.dumps({"features": {"margin_engine": "v7"}}),
    }
    for key, value in over.items():
        (r if key in r else payload)[key] = value
    r["decision_payload_json"] = json.dumps(payload)
    return r


def ledger(path: Path, rows: list[dict]) -> Path:
    path.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(DDL)
    for r in rows:
        conn.execute(
            f"INSERT INTO ledger_records ({', '.join(r)}) VALUES ({', '.join('?' for _ in r)})", list(r.values())
        )
    conn.commit()
    conn.close()
    return path


def season(afternoon: int, evening: int, per_day: int = 10) -> list[dict]:
    out = []
    for kind, n, clock in (("a", afternoon, "13:00"), ("e", evening, "19:00")):
        for i in range(n):
            day = (date(2026, 11, 28) + timedelta(days=i // per_day)).isoformat()
            result = ("loss" if i % 4 else "win") if kind == "a" else ("win" if i % 4 else "loss")
            out.append(row(f"{kind}{i}", day, clock, result))
    return out


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(af, "DEFAULT_RUNTIME", runtime)
    monkeypatch.setattr(af, "OUT", tmp_path / "out")
    monkeypatch.setattr(af, "READ_LOG", tmp_path / "out" / "read_log.jsonl")
    monkeypatch.setattr(af, "RESULT", tmp_path / "out" / "result.json")
    monkeypatch.setattr(af, "GUARD_REPO", sr.make_repo(tmp_path / "repo", af.CLEAN_PATHS))
    assert tmp_path in af.sealed_guard.marker_path(af.GUARD_REPO, af.MARKER_NAME).parents
    monkeypatch.setattr(af, "et_today", lambda: "2027-01-15")
    return runtime


def read(runtime: Path, *extra: str) -> int:
    return af.main(["read", "--allow-outcomes", "--runtime-root", str(runtime), *extra])


def marker() -> Path:
    return af.sealed_guard.marker_path(af.GUARD_REPO, af.MARKER_NAME)


def refused(runtime: Path, *extra: str) -> None:
    with pytest.raises(SystemExit) as ei:
        read(runtime, *extra)
    assert ei.value.code == 2


# ============================================================================================ spec + population
def test_the_scorer_is_tied_to_the_registered_document() -> None:
    assert af.spec_sha() == af.SPEC_SHA256


def test_population_rules(isolated: Path) -> None:
    rows = [
        row("keep"),
        row("low", edge=0.05),
        row("high", edge=0.12),
        row("under", edge=0.0499),
        row("indicative", market_quote_provenance="indicative_slate"),
        row("string_false", market_quote_timestamp_valid="False"),
        row("bool_true", market_quote_timestamp_valid=True, market_quote_provenance="decision_time_executable_quote"),
        row("late", created_at_utc="2026-11-28T23:00:00+00:00"),
        row("eve", "2026-11-20", "22:00"),  # 03:00 UTC on 11-21, still 11-20 Eastern
        row("void", result="push", void_reason="postponed"),
        row("superseded", status="superseded"),
        row("old_id", model_id="ncaab-spread-v6"),
        row("main", ledger_tier="main"),
        row("nocall", decision="NO_CALL"),
    ]
    db = ledger(isolated / "ledgers" / "ledgers.db", rows)
    cohort = af.build_cohort(af.load_rows(db, with_outcomes=False))
    assert sorted(p["pick_id"] for p in cohort["picks"]) == ["bool_true", "keep", "low"]
    assert cohort["exclusions"] == {
        "before_2026_11_21": 1,
        "not_created_before_tip": 1,
        "quote_not_executable": 1,
        "quote_timestamp_not_valid": 1,
        "retired_status": 1,
        "saved_edge_outside_5_to_12pct": 2,
        "voided": 1,
    }


def test_five_pm_eastern_is_evening_and_one_row_per_game_keeps_the_latest(isolated: Path) -> None:
    first = row("old", clock="16:59")
    newer = row("new", clock="16:59", event_id="ev-old", created_at_utc="2026-11-28T20:00:00+00:00",
                home_team="Home old", away_team="Away old")  # fmt: skip
    other_id = row("alias", clock="16:59", created_at_utc="2026-11-28T10:00:00+00:00", home_team="Away old",
                   away_team="Home old")  # fmt: skip
    db = ledger(isolated / "ledgers" / "ledgers.db", [first, newer, other_id, row("five", clock="17:00")])
    cohort = af.build_cohort(af.load_rows(db, with_outcomes=False))
    assert [(p["pick_id"], p["tip_window"]) for p in cohort["picks"]] == [
        ("new", "before_5pm_et"),
        ("five", "5pm_or_later_et"),
    ]
    assert cohort["extra_rows_dropped_by_one_per_game"] == 2
    assert cohort["games_merged_across_event_ids"] == 1


def test_counts_mode_selects_no_outcome_column_and_prints_no_outcome(isolated: Path, capsys) -> None:
    db = ledger(isolated / "ledgers" / "ledgers.db", season(20, 12))
    assert not {"result", "home_score", "away_score"} & set(af.load_rows(db, with_outcomes=False)[0])
    assert af.main(["--runtime-root", str(isolated)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["label"] == "interim, no decision" and out["trigger_met"] is False
    assert out["qualifying_settled_picks"] == {"before_5pm_et": 20, "5pm_or_later_et": 12}
    assert not [k for k in out if k != "primary_rehearsal_on_made_up_grades" and any(w in k for w in OUTCOME_WORDS)]
    assert not af.READ_LOG.exists() and not af.RESULT.exists()


# ============================================================================================ trigger + one read
def test_read_refuses_before_the_trigger(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = isolated / "ledgers" / "ledgers.db"
    ledger(db, season(149, 40))
    refused(isolated)
    ledger(db, season(150, 40))
    monkeypatch.setattr(af, "et_today", lambda: "2026-12-12")  # the 150th afternoon pick's own day
    refused(isolated)
    with pytest.raises(SystemExit):
        af.main(["read", "--runtime-root", str(isolated)])  # no --allow-outcomes
    assert not af.READ_LOG.exists() and not af.RESULT.exists()


def test_read_once_at_the_target_then_refuses(isolated: Path, capsys) -> None:
    extra = [row("later", "2027-01-02", "13:00"), row("later_eve", "2026-12-13", "20:00")]
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60) + extra)
    assert read(isolated) == 0
    result = json.loads(af.RESULT.read_text(encoding="utf-8"))
    assert result["mode"] == "target" and result["cutoff_et_date"] == "2026-12-12"
    assert result["cohort"] == {"before_5pm_et": 150, "5pm_or_later_et": 60}  # nothing after the cutoff day
    primary = result["primary"]
    assert primary["windows"]["before_5pm_et"]["wins"] == 38
    assert primary["afternoon_break_even_pct"] == pytest.approx(51.0)
    assert primary["decision"].startswith("AFTERNOON TIPS WORSE")
    assert "failed" not in result["secondary_never_decisive"]
    capsys.readouterr()
    refused(isolated)
    assert "read once" in capsys.readouterr().err


def test_second_read_is_refused_by_the_log_alone(isolated: Path) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    assert read(isolated) == 0
    af.RESULT.unlink()
    marker().unlink()
    refused(isolated)
    assert not af.RESULT.exists()
    assert len(af.READ_LOG.read_text(encoding="utf-8").splitlines()) == 1


def test_second_read_is_refused_by_the_result_alone(isolated: Path) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    assert read(isolated) == 0
    af.READ_LOG.unlink()
    marker().unlink()
    refused(isolated)
    assert not af.READ_LOG.exists()


def test_second_read_is_refused_by_the_shared_marker_alone(isolated: Path) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    assert read(isolated) == 0
    assert sr.markers(af.GUARD_REPO) == ["ncaab_spread_v7_afternoon.json"]
    af.READ_LOG.unlink()  # as another worktree or branch would see it
    af.RESULT.unlink()
    refused(isolated)
    assert not af.READ_LOG.exists() and not af.RESULT.exists()


def test_a_linked_worktree_cannot_read(isolated: Path, tmp_path: Path, monkeypatch) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    main_repo = af.GUARD_REPO
    monkeypatch.setattr(af, "GUARD_REPO", sr.linked_worktree(main_repo, tmp_path / "linked"))
    refused(isolated)
    assert not af.READ_LOG.exists() and sr.markers(main_repo) == []


@pytest.mark.parametrize("which", ["READ_LOG_REL", "RESULT_REL"])
def test_a_read_committed_on_any_branch_refuses(isolated: Path, which: str) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    sr.commit_on_side_branch(af.GUARD_REPO, getattr(af, which), "{}\n")
    refused(isolated)
    assert not af.READ_LOG.exists() and sr.markers(af.GUARD_REPO) == []


@pytest.mark.parametrize(
    "rel",
    [
        "docs/research/ncaab_spread_v7_afternoon_test.md",
        "scripts/ncaab_research/spread_v7_afternoon/afternoon.py",
        "scripts/ncaab_research/sealed_guard.py",
        "src/model_prediction/portfolio/auto_buyer_tracking.py",
        "src/model_prediction/portfolio/auto_buyer_report.py",
    ],
)
def test_uncommitted_code_or_spec_refuses(isolated: Path, rel: str) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    sr.write(af.GUARD_REPO, rel, "edited\n")
    refused(isolated)
    assert not af.READ_LOG.exists() and sr.markers(af.GUARD_REPO) == []


def test_deadline_read_is_inconclusive_and_is_the_single_read(isolated: Path, monkeypatch) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(40, 30))
    monkeypatch.setattr(af, "et_today", lambda: "2027-02-28")
    refused(isolated)
    monkeypatch.setattr(af, "et_today", lambda: "2027-03-01")
    assert read(isolated) == 0
    result = json.loads(af.RESULT.read_text(encoding="utf-8"))
    assert result["mode"] == "deadline" and result["primary"]["decision"].startswith("INCONCLUSIVE")
    assert result["primary"]["conditions"] is None
    refused(isolated)


def counts(runtime: Path, capsys) -> dict:
    capsys.readouterr()
    assert af.main(["--runtime-root", str(runtime)]) == 0
    return json.loads(capsys.readouterr().out)


def nothing_spent() -> bool:
    return not af.READ_LOG.exists() and not af.RESULT.exists() and sr.markers(af.GUARD_REPO) == []


def accepted_everywhere() -> list[dict]:
    """The accepted counts as the result, the read log and the shared marker recorded them."""
    texts = (af.RESULT.read_text(encoding="utf-8"), af.READ_LOG.read_text(encoding="utf-8"), marker().read_text())
    return [json.loads(text)["accepted_gaps"] for text in texts]


def test_open_picks_block_the_read_unless_the_exact_count_is_accepted(isolated: Path, capsys) -> None:
    pending = [{**row(f"pending{i}", "2026-11-29", "13:00", status="open"), "result": None} for i in range(2)]
    later = {**row("pending_later", "2027-01-02", "13:00", status="open"), "result": None}  # after the cutoff
    ledger(isolated / "ledgers" / "ledgers.db", [*season(150, 60), *pending, later])
    count = counts(isolated, capsys)["open_picks_that_would_block_the_read"]
    assert count == 2
    for extra in ((), ("--accept-open-picks", "1"), ("--accept-open-picks", "3")):
        refused(isolated, *extra)
    assert nothing_spent()
    assert read(isolated, "--accept-open-picks", str(count)) == 0
    assert json.loads(af.RESULT.read_text(encoding="utf-8"))["open_picks_left_out"] == 2
    expected = {"open_picks_that_would_block_the_read": 2, "placeholder_score_picks_that_would_block_the_read": 0}
    assert accepted_everywhere() == [expected] * 3


@pytest.mark.parametrize("flag", ["--accept-open-picks", "--accept-placeholder-scores"])
def test_a_nonzero_count_for_an_absent_gap_refuses(isolated: Path, capsys, flag: str) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    refused(isolated, flag, "1")
    assert f"{flag} 1 was given" in capsys.readouterr().err
    assert nothing_spent()
    assert read(isolated, flag, "0") == 0


@pytest.mark.parametrize("fault", [{"home_score": ""}, {"home_score": "100"}, {"market_probability": None}])
def test_bad_stored_fields_refuse_before_the_read_is_spent(isolated: Path, fault: dict) -> None:
    rows = season(150, 60)
    rows[3] = row("a3", "2026-11-28", "13:00", "loss", **fault)
    ledger(isolated / "ledgers" / "ledgers.db", rows)
    refused(isolated)
    assert not af.READ_LOG.exists() and not af.RESULT.exists()


def test_a_code_fault_does_not_spend_the_read(isolated: Path, monkeypatch) -> None:
    ledger(isolated / "ledgers" / "ledgers.db", season(150, 60))
    monkeypatch.setattr(af, "welch", lambda _a, _b: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        read(isolated)
    assert not af.READ_LOG.exists() and sr.markers(af.GUARD_REPO) == []


def test_resolution_settled_picks_never_supply_a_cover_margin(isolated: Path, capsys) -> None:
    rows = season(150, 60)
    rows[0] = row("a0", "2026-11-28", "13:00", "win", home_score="4", away_score="0")
    rows[1] = row("a1", "2026-11-28", "13:00", "loss", home_score="0", away_score="4")
    later = row("later", "2027-01-02", "13:00", "win", home_score="4", away_score="0")  # after the cutoff
    ledger(isolated / "ledgers" / "ledgers.db", [*rows, later])
    out = counts(isolated, capsys)
    assert out["qualifying_picks_with_a_placeholder_score"] == 3
    count = out["placeholder_score_picks_that_would_block_the_read"]
    assert count == 2
    for extra in ((), ("--accept-placeholder-scores", "1"), ("--accept-placeholder-scores", "3")):
        refused(isolated, *extra)
    assert nothing_spent()
    assert read(isolated, "--accept-placeholder-scores", str(count)) == 0
    result = json.loads(af.RESULT.read_text(encoding="utf-8"))
    afternoon = result["primary"]["windows"]["before_5pm_et"]
    assert result["picks_without_a_cover_margin"] == 2
    assert afternoon["picks"] == 150 and afternoon["picks_with_a_cover_margin"] == 148
    assert afternoon["wins"] == 38
    expected = {"open_picks_that_would_block_the_read": 0, "placeholder_score_picks_that_would_block_the_read": 2}
    assert accepted_everywhere() == [expected] * 3


# ============================================================================================ rule + statistics
def test_statistics_and_the_three_part_rule() -> None:
    z, p = af.two_proportion_z(30, 100, 50, 100)
    assert z == pytest.approx(-2.88675, abs=1e-4) and p == pytest.approx(0.003892, abs=1e-5)
    assert af.two_proportion_z(0, 0, 1, 2) == (None, None)
    picks = [{"pick_id": f"{w}{i}", "tip_window": w, "ask": 0.20}
             for w in af.WINDOWS for i in range(100)]  # fmt: skip
    grades = {}
    for p_ in picks:
        i = int(p_["pick_id"].rsplit("t", 1)[1])
        won = i < (30 if p_["tip_window"] == "before_5pm_et" else 50)
        grades[p_["pick_id"]] = ("win", 4.0 + i % 3) if won else ("loss", -4.0 - i % 3)
    out = af.score(picks, grades, "target")
    # both differences negative and significant, but 30% is above a 20% break-even: no conclusion
    assert out["conditions"] == {
        "both_differences_negative": True,
        "both_p_below_0_05": True,
        "afternoon_win_rate_below_break_even": False,
    }
    assert out["decision"].startswith("NO TIME-OF-DAY EFFECT")
    for p_ in picks:
        p_["ask"] = 0.51
    assert af.score(picks, grades, "target")["decision"].startswith("AFTERNOON TIPS WORSE")


def test_grading_uses_the_selection_oriented_line() -> None:
    base = {"home_score": "70", "away_score": "72", "selection": "away", "line": -1.5, "result": "win"}
    assert af.grade(base) == ("win", 0.5)
    assert af.grade({**base, "selection": "home", "line": 1.5, "result": "loss"}) == ("loss", -0.5)
    assert af.grade({**base, "result": "loss"}) is None
    assert af.grade({**base, "home_score": "0", "away_score": "0", "result": "push", "line": 0.0}) is None
    # settled from the contract resolution: made-up scores, so the stored result stands and no margin exists
    assert af.grade({**base, "home_score": "0", "away_score": "2"}) == ("win", None)


# ============================================================================================ secondary
def buy(pick: str, submitted: str, **over) -> dict:
    r = {
        "pick_id": pick, "model_id": "ncaab-spread-v7", "market_type": "spread", "sport": "ncaab",
        "selection": "home", "status": "settled", "result": "win", "shares": 10, "cost_usd": 5.2, "pnl_usd": 4.8,
        "entry_price": 0.51, "avg_fill_price": 0.52, "edge": 0.06, "market_slug": f"slug-{pick}",
        "token_side": "long", "event_start_utc": "2026-11-28T18:00:00+00:00", "submitted_at_utc": submitted,
    }  # fmt: skip
    return {**r, **over}


def test_secondary_splits_buys_and_counts_only_independent_closes(isolated: Path, capsys) -> None:
    db = ledger(isolated / "ledgers" / "ledgers.db",
                [row("early"), row("close_by"), row("other", edge=0.2)])  # fmt: skip
    buys = [
        buy("early", "2026-11-28T16:00:00+00:00"),
        buy("close_by", "2026-11-28T17:29:00+00:00"),
        buy("other", "2026-11-28T16:00:00+00:00"),
        buy("early", "2026-11-28T16:00:00+00:00", cohort="manual", manual=True),
    ]
    (isolated / "auto_buyer_ledger.jsonl").write_text("".join(json.dumps(b) + "\n" for b in buys), encoding="utf-8")
    snaps = isolated / "odds" / "ncaab" / "2026-11-28"
    snaps.mkdir(parents=True)
    quotes = [{"market_slug": f"slug-{p}", "observed_at_utc": "2026-11-28T17:30:00+00:00",
               "market_state": "MARKET_STATE_OPEN", "long": {"ask": 0.55, "midpoint": 0.54}}
              for p in ("early", "close_by", "other")]  # fmt: skip
    (snaps / "polymarket_snapshots.jsonl").write_text(
        "".join(json.dumps(q) + "\n" for q in quotes), encoding="utf-8"
    )
    out = af.secondary(isolated, db, af.buyer_dates(isolated, "2026-12-01"))
    saved = out["saved_edge_5_to_12pct"]["live"]["before_5pm_et"]
    assert saved["buys"] == 2 and saved["wins"] == 2 and saved["pnl_usd_fee_inclusive"] == pytest.approx(9.6)
    assert saved["mean_fill_price_cents"] == pytest.approx(52.0)
    assert saved["clv_n"] == 1 and saved["clv_cents_mean"] == pytest.approx(3.0)  # the 60 s close is not counted
    assert out["live_ask_edge_5_to_12pct"]["live"]["before_5pm_et"]["buys"] == 3
    assert out["saved_edge_5_to_12pct"]["paper"]["before_5pm_et"]["buys"] == 0
    assert af.main(["--runtime-root", str(isolated), "--rehearse-secondary"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["secondary_rehearsal"] == "ok (1 tip date)"
    assert not {"primary", "windows", "secondary_never_decisive", *OUTCOME_WORDS} & set(printed)
