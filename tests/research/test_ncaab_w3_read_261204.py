"""Synthetic tests for the NCAAB W3 read and coverage count (sealed test A4, addendum-4) and for the daily
report's withholding of the W3 candidate's total accuracy.

Run on demand: ``pytest tests/research/test_ncaab_w3_read_261204.py -o addopts='' -q``.
Ledger, box files, read log and output directory are all temp; the phase-1 feature build (which needs untracked
data) is replaced by made-up feature columns. The committed rule and frozen candidate artifact are the real ones.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sealed_repo_261204 as sr

REPO = Path(__file__).resolve().parents[2]
CH = REPO / "scripts" / "ncaab_research" / "challenger_261127"
FOCUS = REPO / "scripts" / "ncaab_research" / "focus_261127"
for _p in (
    REPO / "src",
    REPO / "scripts" / "ncaab_research" / "feature_lab_261127",
    REPO / "scripts" / "ncaab_research" / "forward_261127",
    CH,
    FOCUS,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("ncaab_challenger_w3_under_test", CH / "challenger.py")
ch = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ch
_spec.loader.exec_module(ch)

DDL = """CREATE TABLE ledger_records (
    pick_id TEXT, ledger_tier TEXT, sport TEXT, model_id TEXT, market_type TEXT, selection TEXT, line REAL,
    edge REAL, market_probability REAL, model_probability REAL, created_at_utc TEXT, event_id TEXT,
    event_start_utc TEXT, model_artifact_hash TEXT, status TEXT, decision_payload_json TEXT)"""
DAYS = [(date(2026, 11, 27) + timedelta(days=n)).isoformat() for n in range(23)]  # 11-27 .. 12-19
OUTCOME_WORDS = ("mae", "brier", "bias", "label", "accuracy", "rmse")


def make_world(root: Path, n: int, no_box_days: tuple[str, ...] = ()) -> Path:
    """``n`` served total v6 events spread over DAYS, one ledger row and one final box file each."""
    rng = np.random.default_rng(7)
    db = root / "ledgers.db"
    root.mkdir(parents=True, exist_ok=True)
    db.unlink(missing_ok=True)
    conn = sqlite3.connect(db)
    conn.execute(DDL)
    for i in range(n):
        day = DAYS[i % len(DAYS)]
        start = f"{day}T23:00:00+00:00"
        mu, scale, line = 145.0 + float(rng.normal(0, 4)), 17.0, 144.5
        p = float(ch.ev.p_above_line(np.array([mu]), np.array([scale]), np.array([line]), np.array(["normal"]))[0])
        payload = {
            "serving_probability": p,
            "home_team": f"Home {i}",
            "away_team": f"Away {i}",
            "model_input_snapshot_json": json.dumps(
                {"features": {"expected_total": mu, "effective_total_sd": scale}}
            ),
        }
        conn.execute(
            "INSERT INTO ledger_records VALUES (?, 'flat', 'ncaab', 'ncaab-total-v6', 'total', 'over', ?, 0.06, "
            "0.5, ?, ?, ?, ?, 'h', 'settled', ?)",
            (f"p{i}", line, p, f"{day}T12:00:00+00:00", f"L{i}", start, json.dumps(payload)),
        )
        if day in no_box_days:
            continue
        folder = root / "boxes" / day
        folder.mkdir(parents=True, exist_ok=True)
        total = int(rng.integers(120, 175))
        box = {
            "event_id": f"E{i}",
            "status": "completed",
            "home": {"team_name": f"Home {i}", "team_id": f"h{i}", "points": total // 2},
            "away": {"team_name": f"Away {i}", "team_id": f"a{i}", "points": total - total // 2},
        }
        (folder / f"E{i}.json").write_text(json.dumps(box), encoding="utf-8")
    conn.commit()
    conn.close()
    (root / "boxes").mkdir(exist_ok=True)
    (root / "pboxes").mkdir(exist_ok=True)
    for path in (root / "boxes").glob("*/*.json"):
        put_player_box(root, path.parent.name, json.loads(path.read_text(encoding="utf-8")))
    return db


def put_player_box(root: Path, day: str, box: dict, fga: int = 60) -> None:
    """The player box of a team box; ``fga`` 0 makes it the empty summary ESPN sometimes serves."""
    side = {s: {"team_name": box[s]["team_name"], "team_id": box[s]["team_id"],
                "totals": {"points": box[s]["points"] if fga else 0, "fga": fga}} for s in ("home", "away")}
    record = {"event_id": box["event_id"], "status_detail": "Final", "neutral": False, **side}
    folder = root / "pboxes" / day
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{box['event_id']}.json").write_text(json.dumps(record), encoding="utf-8")


def fake_features(points: pd.DataFrame, opt_in: bool) -> tuple[pd.DataFrame, dict]:
    art = json.loads(ch.ART_TOTAL.read_text(encoding="utf-8"))
    rng = np.random.default_rng(len(points))
    cols = {c: (0.0 if c.startswith("miss_") else rng.normal(0.3, 0.05, len(points))) for c in art["columns"]}
    return pd.DataFrame({"pick_id": points["pick_id"].to_numpy(), "rated": True, **cols}), {}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "out"
    rule = json.loads((ch.fw.LAB / "rule_feature_lab_261127.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(ch, "OUT", out)
    monkeypatch.setattr(ch, "READ_LOG", out / "read_log.jsonl")
    monkeypatch.setattr(ch, "W3_COVERAGE", out / "w3_coverage.json")
    monkeypatch.setattr(ch, "guard4", lambda *a, **k: "sha-test")
    monkeypatch.setattr(ch, "w3_rule", lambda: rule)
    monkeypatch.setattr(ch, "w3_today", lambda: "2026-12-20")
    monkeypatch.setattr(ch.fp, "build_features", fake_features)
    monkeypatch.setattr(ch.fw, "DEFAULT_LEDGER", tmp_path / "never.db")
    monkeypatch.setattr(ch.fw, "SERVING_BOXES", tmp_path / "w" / "boxes")
    monkeypatch.setattr(ch.fw, "SERVING_PBOXES", tmp_path / "w" / "pboxes")
    tracked = [*ch.W3_TRACKED, "src/model_prediction/__init__.py"]
    monkeypatch.setattr(ch, "GUARD_REPO", sr.make_repo(tmp_path / "repo", tracked))
    assert tmp_path in ch.sealed_guard.marker_path(ch.GUARD_REPO, ch.W3_MARKER).parents

    def build(n: int, no_box_days: tuple[str, ...] = ()) -> Path:
        return make_world(tmp_path / "w", n, no_box_days)

    return build


def read_w3(db: Path, *extra: str) -> int:
    return ch.main(["read", "--window", "W3", "--allow-2027-history", "--allow-2027-outcomes",
                    "--ledgers-db", str(db), *extra])  # fmt: skip


def marker() -> Path:
    return ch.sealed_guard.marker_path(ch.GUARD_REPO, ch.W3_MARKER)


def drop_boxes(event: int, day: str) -> None:
    for base in (ch.fw.SERVING_BOXES, ch.fw.SERVING_PBOXES):
        (base / day / f"E{event}.json").unlink()


def refused(db: Path, *extra: str) -> None:
    with pytest.raises(SystemExit) as ei:
        read_w3(db, *extra)
    assert ei.value.code == 2


# ============================================================================================ trigger
@pytest.mark.parametrize("flags", [[], ["--allow-2027-outcomes"], ["--allow-2027-history"]])
def test_w3_needs_both_opt_ins(world, flags: list[str]) -> None:
    db = world(710)
    with pytest.raises(SystemExit) as ei:
        ch.main(["read", "--window", "W3", "--ledgers-db", str(db), *flags])
    assert ei.value.code == 2 and not ch.READ_LOG.exists()


def test_w3_refuses_before_the_pinned_date(world, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    db = world(760)
    monkeypatch.setattr(ch, "w3_today", lambda: "2026-12-19")
    refused(db)
    assert "not before 2026-12-20" in capsys.readouterr().err
    assert not ch.READ_LOG.exists() and not (ch.OUT / "result_W3.json").exists()


def test_w3_refuses_below_700_settled_games(world, capsys) -> None:
    refused(world(699))
    assert "699 so far" in capsys.readouterr().err
    assert not ch.READ_LOG.exists()


def test_w3_refuses_a_whole_day_without_finals_unless_accepted(world, capsys) -> None:
    db = world(760, ("2026-12-05",))
    refused(db)
    assert "2026-12-05" in capsys.readouterr().err and not ch.READ_LOG.exists()
    assert read_w3(db, "--accept-unscored-events") == 0


def test_w3_refuses_a_partly_missing_day_unless_accepted_and_records_it(world, capsys) -> None:
    db = world(760)
    drop_boxes(0, DAYS[0])  # no box at all: the event cannot be matched
    path = ch.fw.SERVING_BOXES / DAYS[0] / "E23.json"
    box = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**box, "status": "in_progress"}), encoding="utf-8")
    (ch.fw.SERVING_PBOXES / DAYS[0] / "E23.json").unlink()  # matched, but no final
    refused(db)
    err = capsys.readouterr().err
    assert "1 served events have no ESPN match and 1 have no local final" in err
    assert not ch.READ_LOG.exists() and sr.markers(ch.GUARD_REPO) == []
    assert read_w3(db, "--accept-unscored-events") == 0
    result = json.loads((ch.OUT / "result_W3.json").read_text(encoding="utf-8"))
    assert result["games"] == 758
    assert result["accepted_gaps"]["espn_unmatched_or_ambiguous"] == 1
    assert result["accepted_gaps"]["called_events_without_a_final"] == 1


@pytest.mark.parametrize("fault", ["absent", "empty"])
def test_w3_refuses_a_game_without_a_player_box_unless_accepted(world, fault: str, capsys) -> None:
    db = world(710)
    if fault == "absent":
        (ch.fw.SERVING_PBOXES / DAYS[0] / "E0.json").unlink()
    else:
        box = json.loads((ch.fw.SERVING_BOXES / DAYS[0] / "E0.json").read_text(encoding="utf-8"))
        put_player_box(ch.fw.SERVING_BOXES.parent, DAYS[0], box, fga=0)
    refused(db)
    assert "1 completed games have no usable player box" in capsys.readouterr().err
    assert not ch.READ_LOG.exists()
    assert read_w3(db, "--accept-feature-gaps") == 0
    result = json.loads((ch.OUT / "result_W3.json").read_text(encoding="utf-8"))
    assert result["games"] == 710  # the team box still supplies the final
    assert result["accepted_gaps"]["team_box_games_without_a_player_box"] == 1


def test_w3_refuses_unrated_games_unless_accepted(world, monkeypatch) -> None:
    def one_unrated(points: pd.DataFrame, opt_in: bool):
        feats, man = fake_features(points, opt_in)
        feats.loc[feats["pick_id"] == "p0", "rated"] = False
        return feats, man

    db = world(710)
    monkeypatch.setattr(ch.fp, "build_features", one_unrated)
    refused(db)
    assert not ch.READ_LOG.exists() and sr.markers(ch.GUARD_REPO) == []
    assert read_w3(db, "--accept-feature-gaps") == 0
    result = json.loads((ch.OUT / "result_W3.json").read_text(encoding="utf-8"))
    assert result["rated_rows"] == 709 and result["accepted_gaps"]["unrated_rows"] == 1


def test_w3_feature_history_leaves_out_empty_player_summaries(world, monkeypatch) -> None:
    seen: list = []
    original = ch.fw.event_from_player_box
    empty = {"status_detail": "Final", "home": {"totals": {"points": 0, "fga": 0}},
             "away": {"totals": {"points": 0, "fga": 0}}}  # fmt: skip

    def looking(points: pd.DataFrame, opt_in: bool):
        seen.append(ch.fw.event_from_player_box(empty, {}))
        return fake_features(points, opt_in)

    db = world(710)
    monkeypatch.setattr(ch.fp, "build_features", looking)
    assert read_w3(db) == 0
    assert seen and set(seen) == {None}
    assert ch.fw.event_from_player_box is original


def test_w3_code_fault_does_not_spend_the_read(world, monkeypatch: pytest.MonkeyPatch) -> None:
    db = world(710)
    monkeypatch.setattr(ch, "accuracy_block", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        read_w3(db)
    assert not ch.READ_LOG.exists() and sr.markers(ch.GUARD_REPO) == []


# ============================================================================================ the single read
def test_w3_reads_once_with_the_pinned_primary_and_secondary(world, capsys) -> None:
    db = world(700)
    assert read_w3(db) == 0
    result = json.loads((ch.OUT / "result_W3.json").read_text(encoding="utf-8"))
    assert result["games"] == 700 and result["first_day"] == "2026-11-27" and result["last_day"] == "2026-12-19"
    primary = result["primary_total_mae"]
    diff = primary["served_minus_candidate"]
    assert diff["point"] == pytest.approx(primary["served_v6"] - primary["candidate"])
    assert result["label"] == ch.w3_label(diff["ci95"])
    assert set(result["accuracy"]) == {"served", "candidate"}  # no shift arm, spread arm or PnL
    assert "pnl" not in result and "secondary_over_brier" in result
    log = [json.loads(x) for x in ch.READ_LOG.read_text(encoding="utf-8").splitlines()]
    assert [e["window"] for e in log] == ["W3"]
    capsys.readouterr()
    refused(db)
    assert "already read" in capsys.readouterr().err


def test_w3_second_read_is_refused_by_the_log_alone(world) -> None:
    db = world(710)
    assert read_w3(db) == 0
    (ch.OUT / "result_W3.json").unlink()
    marker().unlink()
    refused(db)
    assert not (ch.OUT / "result_W3.json").exists()


def test_w3_second_read_is_refused_by_the_result_alone(world) -> None:
    db = world(710)
    assert read_w3(db) == 0
    ch.READ_LOG.unlink()
    marker().unlink()
    refused(db)
    assert not ch.READ_LOG.exists()


def test_w3_second_read_is_refused_by_the_shared_marker_alone(world) -> None:
    db = world(710)
    assert read_w3(db) == 0
    assert sr.markers(ch.GUARD_REPO) == ["ncaab_w3_total_challenger.json"]
    ch.READ_LOG.unlink()  # as another worktree or branch would see it
    (ch.OUT / "result_W3.json").unlink()
    refused(db)
    assert not ch.READ_LOG.exists() and not (ch.OUT / "result_W3.json").exists()


def test_w3_cannot_be_read_from_a_linked_worktree(world, tmp_path: Path, monkeypatch) -> None:
    db = world(710)
    main_repo = ch.GUARD_REPO
    monkeypatch.setattr(ch, "GUARD_REPO", sr.linked_worktree(main_repo, tmp_path / "linked"))
    refused(db)
    assert not ch.READ_LOG.exists() and sr.markers(main_repo) == []


@pytest.mark.parametrize(
    ("which", "text"),
    [("W3_RESULT_REL", "{}\n"), ("W3_READ_LOG_REL", '{"addendum4_sha256": "x", "window": "W3"}\n')],
)
def test_w3_committed_on_any_branch_refuses(world, which: str, text: str) -> None:
    db = world(710)
    sr.commit_on_side_branch(ch.GUARD_REPO, getattr(ch, which), text)
    refused(db)
    assert not ch.READ_LOG.exists() and sr.markers(ch.GUARD_REPO) == []


def test_w3_the_committed_w1_and_w2_lines_do_not_block(world) -> None:
    db = world(710)
    sr.commit(ch.GUARD_REPO, ch.W3_READ_LOG_REL, '{"window": "W1"}\n{"window": "W2"}\n')
    assert read_w3(db) == 0


@pytest.mark.parametrize(
    "rel",
    [
        "scripts/ncaab_research/challenger_261127/challenger.py",
        "scripts/ncaab_research/forward_261127/forward.py",  # untracked there: also unclean
        "src/model_prediction/__init__.py",
    ],
)
def test_w3_needs_the_scoring_code_committed_clean(world, rel: str, capsys) -> None:
    db = world(710)
    sr.write(ch.GUARD_REPO, rel, "edited\n")
    refused(db)
    assert "uncommitted changes" in capsys.readouterr().err
    assert not ch.READ_LOG.exists() and sr.markers(ch.GUARD_REPO) == []


def test_w3_cohort_is_the_earliest_pretip_row_on_complete_days(world) -> None:
    db = world(46)
    conn = sqlite3.connect(db)
    for pid, created in (("late", "2026-11-27T20:00:00+00:00"), ("posttip", "2026-11-27T01:00:00+00:00")):
        conn.execute(
            "INSERT INTO ledger_records SELECT ?, ledger_tier, sport, model_id, market_type, selection, line, edge, "
            "market_probability, model_probability, ?, event_id, event_start_utc, model_artifact_hash, status, "
            "decision_payload_json FROM ledger_records WHERE pick_id = 'p0'",
            (pid, created if pid == "late" else "2026-11-28T01:00:00+00:00"),
        )
    conn.commit()
    conn.close()
    d = ch.w3_cohort(db, "2026-11-29")
    assert sorted(d["game_day"].unique()) == ["2026-11-27", "2026-11-28"]  # 11-29 itself is not over
    assert "p0" in set(d["pick_id"]) and not {"late", "posttip"} & set(d["pick_id"])


def test_w3_counts_one_espn_game_once_keeping_the_earliest_row(world) -> None:
    db = world(46)
    conn = sqlite3.connect(db)
    for pid, event, created in (("twin_late", "L-b", "2026-11-27T15:00:00+00:00"),
                                ("twin_early", "L-c", "2026-11-27T09:00:00+00:00")):  # fmt: skip
        conn.execute(
            "INSERT INTO ledger_records SELECT ?, ledger_tier, sport, model_id, market_type, selection, line, "
            "edge, market_probability, model_probability, ?, ?, event_start_utc, model_artifact_hash, status, "
            "decision_payload_json FROM ledger_records WHERE pick_id = 'p0'",
            (pid, created, event),
        )
    conn.commit()
    conn.close()
    d = ch.w3_cohort(db, "2026-12-20")
    counts = ch.w3_counts(d, ch.w3_join(d, "2026-12-20"), "2026-12-20")
    assert counts["w3_served_total_v6_events_so_far"] == 46 and counts["w3_settled_locally_now"] == 46
    assert counts["duplicate_espn_rows_dropped"] == 2
    assert "twin_early" in set(d["pick_id"]) and not {"p0", "twin_late"} & set(d["pick_id"])


def test_w3_label_follows_the_interval() -> None:
    assert ch.w3_label([0.01, 0.2]) == "IMPROVES-ACCURACY"
    assert ch.w3_label([-0.2, -0.01]) == "WORSE"
    assert ch.w3_label([0.0, 0.2]) == "NO-DIFFERENCE" and ch.w3_label([-0.1, 0.1]) == "NO-DIFFERENCE"


# ============================================================================================ coverage count
def test_coverage_counts_settled_games_once_boxes_exist_and_writes_nothing(world, capsys) -> None:
    db = world(100, ("2026-12-05",))
    assert ch.main(["w3-coverage", "--ledgers-db", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    missing = sum(1 for i in range(100) if DAYS[i % len(DAYS)] == "2026-12-05")
    assert out["w3_served_total_v6_events_so_far"] == 100
    assert out["w3_settled_locally_now"] == 100 - missing
    assert out["days_with_served_events_and_no_local_final"] == ["2026-12-05"]
    assert out["trigger_met"] is False
    assert out["espn_unmatched_or_ambiguous"] == missing and out["called_events_without_a_final"] == 0
    assert out["team_box_games_without_a_player_box"] == 0 and out["rated_rows"] is None
    assert out["read_refusals_other_than_trigger"] == []
    assert not [k for k in out if any(w in k for w in OUTCOME_WORDS)]
    assert not ch.W3_COVERAGE.exists() and not ch.READ_LOG.exists()


def test_coverage_rehearsal_builds_and_scores_made_up_totals(world, capsys) -> None:
    db = world(60)
    assert ch.main(["w3-coverage", "--allow-2027-history", "--ledgers-db", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["rehearsal"].startswith("ok (60 rows")
    assert out["rated_rows"] == 60 and out["unrated_rows"] == 0
    assert not [k for k in out if any(w in k for w in OUTCOME_WORDS)]
    assert not ch.READ_LOG.exists()


def test_a_final_without_points_is_never_a_score(world) -> None:
    db = world(46)
    for event in (0, 23):
        path = ch.fw.SERVING_BOXES / DAYS[0] / f"E{event}.json"
        box = json.loads(path.read_text(encoding="utf-8"))
        box["home"]["points"] = box["away"]["points"] = 0
        path.write_text(json.dumps(box), encoding="utf-8")
    (ch.fw.SERVING_PBOXES / DAYS[0] / "E0.json").unlink()  # E0: nothing else can score it; E23 has a player box
    d = ch.w3_cohort(db, "2026-12-20")
    joined = ch.w3_join(d, "2026-12-20")
    counts = ch.w3_counts(d, joined, "2026-12-20")
    assert counts["w3_served_total_v6_events_so_far"] == 46 and counts["w3_settled_locally_now"] == 45
    assert joined.loc[joined["pick_id"] == "p23", "actual_total"].iloc[0] > 100


# ============================================================================================ daily report gate
def test_daily_report_withholds_until_the_w3_read_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import challenger
    import daily_report as dr

    seen: list[bool] = []
    monkeypatch.setattr(challenger, "READ_LOG", tmp_path / "read_log.jsonl")
    monkeypatch.setattr(dr, "REPORT", tmp_path / "report.jsonl")
    monkeypatch.setattr(dr.c, "et_today", lambda: "2027-01-10")  # past the date gate
    monkeypatch.setattr(dr, "check_day", lambda *a: None)
    monkeypatch.setattr(dr, "research_section", lambda day, partial, w3_open: (seen.append(w3_open), ([], []))[1])
    monkeypatch.setattr(dr, "shadow_section", lambda day: ([], {}))
    monkeypatch.setattr(dr, "scoreboard_section", lambda *a: [])
    monkeypatch.setattr(dr, "buyer_section", lambda day: [])
    dr.c.append_jsonl(dr.REPORT, [{"date": "2026-12-01", "section": "_accuracy", "rule": "total",
                                   "market": "total", "n_games": 900}])  # past the game gate
    dr.score_day("2027-01-09")
    sha = challenger.add4_sha()
    challenger.append_read_line(sha, "W1")
    challenger.append_read_line("another-addendum", "W3")
    dr.score_day("2027-01-09")
    challenger.append_read_line(sha, "W3")
    dr.score_day("2027-01-09")
    assert seen == [False, False, True]


def research_frame() -> pd.DataFrame:
    """Two spread and two total decision points with made-up finals."""
    rows = []
    for i, market in enumerate(("spread", "spread", "total", "total")):
        total = market == "total"
        rows.append({
            "pick_id": f"r{i}", "market_type": market, "role": "point", "no_call": None, "no_call_r": None,
            "game_day": "2026-11-28", "espn_event_id": f"E{i}", "decision_ts": 1.0 * i, "tip_ts": 1e5,
            "model_uncertainty": 0.02, "selection": "over" if total else "home", "ask": 0.5, "edge": 0.07,
            "units_stored": 1.0, "ask_home_over": 0.5, "ask_away_under": 0.52, "quote_age_min": 1.0,
            "p_served": 0.6, "p_r": 0.62, "p_r_unshrunk": 0.62, "mu": 150.0 if total else 4.0,
            "mu_r": 148.0 if total else 3.0, "mu_r_point": 3.0, "line_home": 144.5 if total else 2.5,
            "L": None, "r": None, "p_v10": 0.5, "p_centre_k": 0.5, "p_a1": 0.5,
            "actual_total": 140.0 + i, "actual_margin": 5.0 - i, "home_team": f"H{i}", "away_team": f"A{i}",
            "created_at_utc": "2026-11-28T10:00:00+00:00", "event_start_utc": "2026-11-28T20:00:00+00:00",
        })  # fmt: skip
    return pd.DataFrame(rows)


@pytest.mark.parametrize("w3_open", [False, True])
def test_research_section_shows_nothing_of_the_research_total_while_w3_is_closed(monkeypatch, w3_open) -> None:
    import daily_report as dr

    monkeypatch.setattr(dr.frame, "build", lambda days: research_frame())
    monkeypatch.setattr(dr.compare, "join_all", lambda df, day: df)
    recs, acc = dr.research_section("2026-11-28", False, w3_open)
    rules = {r["rule"] for r in recs}
    assert "spread:research_fixed_rule" in rules and "total:control_served_prob_fixed_rule" in rules
    assert any(r.startswith("total:research") for r in rules) is w3_open
    total = next(a for a in acc if a["market"] == "total")
    assert any(k.startswith("sum_") for k in total) is w3_open
    assert total.get("n_games", total.get("n")) == 2  # the game count stays
    assert any(k.startswith("sum_") for k in next(a for a in acc if a["market"] == "spread"))


def sealed_records() -> list[dict]:
    bet = {"sizing": "flat", "bets": 3, "staked_u": 3.0, "pnl_u": 1.0, "wins": 2, "losses": 1}
    acc = {"section": "_accuracy", "sizing": "-", "n": 3, "sum_abs_err_served": 3.0, "sum_abs_err_research": 2.0,
           "n_binary": 3, "sum_brier_served": 0.7, "sum_brier_research": 0.6}  # fmt: skip
    out = [{"date": "2026-11-28", "section": s, "rule": r, **bet} for s, r in (
        ("research_vs_served", "total:research_fixed_rule"), ("research_vs_served", "total:research_pinned"),
        ("research_vs_served", "total:served_as_served_one_per_game_market"),
        ("research_vs_served", "spread:research_fixed_rule"), ("shadow_log", "total:research|fixed"),
        ("shadow_log", "total:control_served|fixed"), ("shadow_log", "spread:research|fixed"))]  # fmt: skip
    out += [{**acc, "date": "2026-11-28", "rule": m, "market": m} for m in ("total", "spread")]
    return out


@pytest.mark.parametrize("logged", [False, True])
def test_daily_report_never_renders_sealed_rows_before_the_read(tmp_path: Path, monkeypatch, logged) -> None:
    """Rows an earlier run already stored must not reach the cumulative tables either."""
    import challenger
    import daily_report as dr

    monkeypatch.setattr(challenger, "READ_LOG", tmp_path / "read_log.jsonl")
    monkeypatch.setattr(dr, "REPORT", tmp_path / "report.jsonl")
    monkeypatch.setattr(dr, "REPORT_MD", tmp_path / "report.md")
    monkeypatch.setattr(dr.c, "OUT", tmp_path)
    monkeypatch.setattr(dr.c, "et_today", lambda: "2026-11-27")  # nothing new to score
    dr.c.append_jsonl(dr.REPORT, sealed_records())
    if logged:
        challenger.append_read_line(challenger.add4_sha(), "W3")
    assert dr.main([]) == 0
    cum = json.loads((tmp_path / "daily_report_cumulative.json").read_text(encoding="utf-8"))
    rules = {(r["section"], r["rule"]) for r in cum["rules"]}
    sealed = {("research_vs_served", "total:research_fixed_rule"), ("research_vs_served", "total:research_pinned"),
              ("shadow_log", "total:research|fixed"), ("shadow_log", "total:control_served|fixed")}  # fmt: skip
    assert (sealed <= rules) is logged and bool(sealed & rules) is logged
    assert ("research_vs_served", "spread:research_fixed_rule") in rules
    assert ("total" in cum["accuracy"]) is logged and "spread" in cum["accuracy"]
    assert ("total:research" in (tmp_path / "report.md").read_text(encoding="utf-8")) is logged


@pytest.mark.parametrize("logged", [False, True])
def test_compare_read_opens_the_research_total_only_after_the_w3_read(tmp_path: Path, monkeypatch, logged) -> None:
    import challenger
    import compare

    seen: dict = {}

    def fake_score(j, pin, w3_open):
        seen["score"] = w3_open
        return {}

    def fake_sides(j, pin, w3_open=False):
        seen["sides"] = w3_open
        return j

    monkeypatch.setattr(challenger, "READ_LOG", tmp_path / "read_log.jsonl")
    monkeypatch.setattr(challenger, "w3_allowed", lambda *a: True)  # the date-and-700 gate is not enough
    monkeypatch.setattr(compare, "guard", lambda: "pin")
    monkeypatch.setattr(compare.c, "read_json", lambda p: {"stop": False, "pinned_rules": {}})
    monkeypatch.setattr(compare.frame, "last_complete_day", lambda: "2026-11-28")
    monkeypatch.setattr(compare, "load_frame", research_frame)
    monkeypatch.setattr(compare, "clean_frame", lambda last: pd.DataFrame())
    monkeypatch.setattr(compare, "append_read_line", lambda *a: None)
    monkeypatch.setattr(compare, "join_all", lambda df, last: df)
    monkeypatch.setattr(compare, "score", fake_score)
    monkeypatch.setattr(compare, "family", lambda res: {"members": []})
    monkeypatch.setattr(compare, "side_by_side", fake_sides)
    monkeypatch.setattr(compare.c, "write_json", lambda *a: None)
    monkeypatch.setattr(compare, "SIDE_CSV", tmp_path / "side.csv")
    if logged:
        challenger.append_read_line(challenger.add4_sha(), "W3")
    assert compare.cmd_read(None) == 0
    assert seen == {"score": logged, "sides": logged}


@pytest.mark.parametrize("w3_open", [False, True])
def test_compare_clean_total_block_holds_no_research_figure_while_closed(monkeypatch, w3_open) -> None:
    import compare

    pin = {"pinned_rules": {}}
    rules = ("served_as_served_one_per_game_market", "research_fixed_rule")
    pairs = ("research_fixed_rule-minus-control_served_prob_fixed_rule:flat",
             "control_served_prob_fixed_rule-minus-served_as_served_one_per_game_market:flat")  # fmt: skip

    def fake_pnl(*args):
        return {"rules": {k: {"flat": {}, "edge": {}} for k in rules}, "paired": {k: {} for k in pairs},
                "legacy_no_ask_graded_rows": 0}  # fmt: skip

    monkeypatch.setattr(compare, "pnl_block", fake_pnl)
    monkeypatch.setattr(compare, "accuracy", lambda d, m: {"figures": 1})
    res = compare.score(research_frame().assign(role="point"), pin, w3_open)
    total = res["total"]["windows"]["clean"]
    for part in (total["pnl"]["rules"], total["pnl"]["paired"], total["pnl_rebated_fee"]):
        assert any("research" in k for k in part) is w3_open
    assert (total["accuracy"] == {"figures": 1}) is w3_open
    assert "research_fixed_rule" in res["spread"]["windows"]["clean"]["pnl"]["rules"]
    sides = compare.side_by_side(research_frame().assign(no_call_r=None), pin, w3_open)
    assert set(sides["market"]) == ({"spread", "total"} if w3_open else {"spread"})
