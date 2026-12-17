"""Forward logger and one-time scorer for the frozen NBA December challengers."""

import json
import sys
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/nba_research/dec26_accuracy"))

import forward as fw
import score


def game(event_id, minutes_to_cutoff):
    tip = datetime.now(UTC) + timedelta(minutes=60 + minutes_to_cutoff)
    return {"id": event_id, "tip": tip.isoformat(), "home": "Boston Celtics", "away": "Miami Heat",
            "season_type": "regular-season"}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "research" / "nba_dec26_accuracy").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def sent(monkeypatch):
    calls = []

    def fake(_root, _work, model, _day, rows):
        calls.append((model, rows))
        return "ok"

    monkeypatch.setattr(fw, "predict_date", fake)
    return calls


def run(root, model, games):
    status = {}
    fw.run_model(root, fw.work_dir(root), model, "2026-12-20", games, status)
    return status


def test_nothing_is_issued_before_the_window(root, sent):
    run(root, "winner", [game("a", 30)])
    assert sent == []


def test_waits_for_a_spread_while_another_tick_remains(root, sent, monkeypatch):
    monkeypatch.setattr(fw, "winner_packets", lambda *a: {"a": {"point": 1.0}})
    monkeypatch.setattr(fw, "spread_quotes", lambda *a: {})
    run(root, "winner", [game("a", 9)])
    assert sent == []
    run(root, "winner", [game("a", 3)])
    assert [row["id"] for row in sent[0][1]] == ["a"] and "spread" not in sent[0][1][0]


def test_ready_winner_waits_for_the_last_tick_so_it_takes_the_newest_spread(root, sent, monkeypatch):
    monkeypatch.setattr(fw, "winner_packets", lambda *a: {"a": {"point": 1.0}})
    monkeypatch.setattr(fw, "spread_quotes", lambda *a: {"a": {"line": 1.5}})
    run(root, "winner", [game("a", 9)])
    assert sent == []
    monkeypatch.setattr(fw, "spread_quotes", lambda *a: {"a": {"line": 2.5}})
    run(root, "winner", [game("a", 4)])
    row = sent[0][1][0]
    assert row["spread"] == [{"line": 2.5}] and row["winner"]["published"] == row["winner"]["observed"]


def test_a_build_failure_still_leaves_a_row_at_last_chance(root, sent, monkeypatch):
    def broken(*_args):
        raise RuntimeError("feed down")

    monkeypatch.setattr(fw, "total_packets", broken)
    status = run(root, "total", [game("a", 2)])
    assert "feed down" in status["total_build_error"]
    assert "total" not in sent[0][1][0]


def test_ready_total_is_sent_at_once(root, sent, monkeypatch):
    monkeypatch.setattr(fw, "total_packets", lambda *a: {"a": {"point": 220.0}})
    run(root, "total", [game("a", 9)])
    assert [row["id"] for row in sent[0][1]] == ["a"]


def test_a_hung_build_still_leaves_a_row_at_last_chance(root, sent, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(fw, "BUILD_SECONDS", 0.05)
    monkeypatch.setattr(fw, "total_packets", lambda *a: release.wait(10))
    status = run(root, "total", [game("a", 2)])
    release.set()
    assert "TimeoutError" in status["total_build_error"]
    assert "total" not in sent[0][1][0]


def test_the_kept_winner_row_is_sent_when_the_last_tick_cannot_build(root, sent, monkeypatch):
    monkeypatch.setattr(fw, "winner_packets", lambda *a: {"a": {"point": 1.0}})
    monkeypatch.setattr(fw, "spread_quotes", lambda *a: {"a": {"line": 1.5}})
    run(root, "winner", [game("a", 9)])

    def broken(*_args):
        raise RuntimeError("feed down")

    monkeypatch.setattr(fw, "winner_packets", broken)
    run(root, "winner", [game("a", 3)])
    row = sent[0][1][0]
    assert row["winner"]["point"] == 1.0 and row["spread"] == [{"line": 1.5}]


def test_a_build_that_outlasts_an_early_tick_is_not_recorded_as_a_miss(root, sent, monkeypatch):
    def broken(*_args):
        raise TimeoutError("cold build")

    monkeypatch.setattr(fw, "total_packets", broken)
    status = {}
    # The tick began with a later tick still to come, though less than that is left by now.
    fw.run_model(root, fw.work_dir(root), "total", "2026-12-20", [game("a", 5)], status,
                 datetime.now(UTC) - timedelta(minutes=2))
    assert "cold build" in status["total_build_error"] and sent == []


def test_an_early_tick_gets_longer_to_build_than_the_last_one():
    now = datetime.now(UTC)
    assert fw.build_seconds([game("a", 9)], now) > fw.build_seconds([game("a", 4)], now) == fw.BUILD_SECONDS


def test_the_last_build_leaves_time_to_send_before_the_cutoff():
    now = datetime.now(UTC)
    assert fw.build_seconds([game("a", 1)], now) <= 30
    assert fw.build_seconds([game("a", 0.3)], now) == 0


def test_a_failed_scoreboard_call_falls_back_to_the_same_days_schedule(tmp_path, monkeypatch):
    games = [{"id": "a", "tip": "2026-12-21T00:00:00+00:00"}]
    monkeypatch.setattr(fw, "scheduled_games", lambda _payload: games)
    up = SimpleNamespace(scoreboard=lambda *a: {})

    def fail(*_args):
        raise RuntimeError("espn down")

    down = SimpleNamespace(scoreboard=fail)
    assert fw.todays_games(tmp_path, up, "2026-12-20") == games
    assert fw.todays_games(tmp_path, down, "2026-12-20") == games
    with pytest.raises(RuntimeError):
        fw.todays_games(tmp_path, down, "2026-12-21")


def test_a_malformed_capture_line_does_not_blank_the_spreads(tmp_path, monkeypatch):
    g = {"id": "a", "tip": "2027-01-05T00:00:00+00:00", "home": "h", "away": "a"}
    folder = tmp_path / "odds" / "nba" / "2027-01-04"
    folder.mkdir(parents=True)
    lines = [{"market_type": "spread", "observed_at_utc": "2027-01-04T22:00:00+00:00", "event_start_utc": start}
             for start in (g["tip"], "not a time")]
    (folder / "polymarket_snapshots.jsonl").write_text("\n".join(json.dumps(x) for x in lines))

    def fake(records, _game):
        for rec in records:
            fw.pp.utc(rec["event_start_utc"])
        return {"used": len(records)}

    monkeypatch.setattr(fw.pp, "main_spread", fake)
    assert fw.spread_quotes(tmp_path, [g], datetime(2027, 1, 6, tzinfo=UTC)) == {"a": {"used": 1}}


def test_a_spread_quoted_under_polymarkets_clippers_name_reaches_the_game(tmp_path):
    # The frozen side_of expects ESPN's "LA Clippers" but Polymarket's capture says "Los Angeles Clippers".
    tip = "2027-01-05T00:00:00+00:00"
    game = {"id": "a", "tip": tip, "home": "Charlotte Hornets", "away": "LA Clippers"}
    capture_dir = tmp_path / "odds" / "nba" / "2027-01-04"
    capture_dir.mkdir(parents=True)
    capture = {"market_type": "spread", "observed_at_utc": "2027-01-04T22:00:00+00:00",
               "event_start_utc": tip, "team": "Los Angeles Clippers", "line": 4.5, "market_slug": "x",
               "long": {"bid": 0.49, "ask": 0.51, "midpoint": 0.5}}
    (capture_dir / "polymarket_snapshots.jsonl").write_text(json.dumps(capture))
    assert fw.team_name_alias("Los Angeles Clippers") == "LA Clippers"
    quote = fw.spread_quotes(tmp_path, [game], datetime(2027, 1, 6, tzinfo=UTC))
    assert quote["a"]["line"] == 4.5


def test_backfill_cannot_fill_a_gap_in_live_logging():
    with pytest.raises(ValueError, match="replay packets stop"):
        fw.backfill(date(2027, 1, 10))


def test_missed_cutoff_goes_to_study_without_building_a_forecast(root, sent, monkeypatch):
    monkeypatch.setattr(fw, "total_packets", lambda *a: pytest.fail("built after the cutoff"))
    run(root, "total", [game("a", -5)])
    assert [row["id"] for row in sent[0][1]] == ["a"]
    assert not (fw.work_dir(root) / "packets").exists()


def test_a_recorded_game_is_not_sent_again(root, sent):
    event = fw.hashlib.sha256(b"a").hexdigest()[:16]
    (fw.records_dir(root) / f"2026-12-20-total-{event}.json").write_text("{}")
    run(root, "total", [game("a", 2)])
    assert sent == []


def test_history_uses_fetch_time_for_live_packets_and_noon_next_day_for_replay(tmp_path):
    tip = "2026-12-05T00:30:00+00:00"
    for event_id, extra in (("live", {}), ("old", {"replay": True}), ("open", {})):
        fw.keep_packet(tmp_path, {"id": event_id, "tip": tip, "home": "h", "away": "a"}, {"point": 220.0} | extra)
    fetched = "2026-12-05T04:00:00+00:00"
    fw.write_json(tmp_path / "finals.json", {k: {"total": 1, "observed": fetched} for k in ("live", "old")})
    rows = {row["id"]: row for row in fw.history_rows(tmp_path)}
    assert set(rows) == {"live", "old"}
    assert rows["live"]["final"]["observed"] == fetched
    assert rows["old"]["final"]["observed"] == "2026-12-05T17:00:00+00:00"


def test_first_packet_for_a_game_is_kept(tmp_path):
    g = {"id": "a", "tip": "2026-12-20T00:00:00+00:00", "home": "h", "away": "a"}
    fw.keep_packet(tmp_path, g, {"point": 1.0})
    fw.keep_packet(tmp_path, g, {"point": 2.0})
    assert json.loads((tmp_path / "packets" / "a.json").read_text())["total"]["point"] == 1.0


def test_v14_fallback_context_gives_no_packet():
    assert fw.v14_point(None, {}, {"fallback": True, "hl_blend": 220.0}) is None
    assert fw.v14_point(None, {}, {}) is None


@pytest.mark.parametrize("checkout", [b"a\nb\n", b"a\r\nb\r\n"])
def test_artifact_pin_ignores_line_endings(tmp_path, checkout):
    path = tmp_path / "artifact.json"
    path.write_bytes(checkout)
    for pinned_bytes in (b"a\nb\n", b"a\r\nb\r\n"):
        assert fw.pinned(path, fw.hashlib.sha256(pinned_bytes).hexdigest())
    assert not fw.pinned(path, fw.hashlib.sha256(b"a\nc\n").hexdigest())


def record(root, model, event_id, cutoff, **row):
    event = fw.hashlib.sha256(event_id.encode()).hexdigest()[:16]
    tip = (datetime.fromisoformat(cutoff) + timedelta(hours=1)).isoformat()
    body = {"spec_sha256": fw.SPECS[model], "row": {"id": event_id, "tip": tip, "cutoff": cutoff} | row}
    (fw.records_dir(root) / f"x-{model}-{event}.json").write_text(json.dumps(body))


def test_counts_split_at_the_cohort_start_and_carry_no_forecast_fields(root):
    record(root, "total", "early", "2026-12-20T23:00:00+00:00", status="PREDICTION", point=231.5)
    record(root, "total", "in", "2027-01-02T23:00:00+00:00", status="NO_CALL", reason="missed_cutoff")
    out = fw.counts(root)
    assert out["total"] == {"cohort_games": 1, "of": 500, "cohort": {"missed_cutoff": 1},
                            "before_cohort": {"PREDICTION": 1}}
    assert "231.5" not in json.dumps(out)


def test_no_scoreboard_is_loaded_before_500_games(root, monkeypatch, tmp_path):
    monkeypatch.setattr(score, "CLAIMS", tmp_path / "claims")
    record(root, "winner", "a", "2027-01-02T23:00:00+00:00", status="PREDICTION")
    out = score.read(root, "winner", datetime(2027, 6, 1, tzinfo=UTC), lambda _d: pytest.fail("loaded scores"))
    assert out == {"model": "winner", "read": False, "cohort_games": 1, "of": 500}
    assert not (tmp_path / "claims").exists()


def test_the_slate_holding_the_500th_game_must_be_over():
    rows = {str(i): {"tip": "2027-03-10T00:30:00+00:00"} for i in range(500)}
    assert score.last_slate(rows, datetime(2027, 3, 10, 16, tzinfo=UTC)) is None
    assert score.last_slate(rows, datetime(2027, 3, 10, 18, tzinfo=UTC)) == date(2027, 3, 9)


def test_read_is_one_time(root, monkeypatch, tmp_path):
    monkeypatch.setattr(score, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(fw, "TARGET_GAMES", 1)
    record(root, "total", "a", "2026-12-31T23:00:00+00:00", status="PREDICTION", point=221.0, base_point=230.0)
    event = {
        "status": {"type": {"completed": True}},
        "competitions": [{"competitors": [{"homeAway": "home", "score": "110"}, {"homeAway": "away", "score": "110"}]}],
    }
    games = [{"id": "a", "tip": "2027-01-01T00:00:00+00:00", "event": event}]
    monkeypatch.setattr(fw, "scheduled_games", lambda _payload: games)
    now = datetime(2027, 2, 1, tzinfo=UTC)
    out = score.read(root, "total", now, lambda _d: {})
    assert out["read"] and out["games"] == out["paired"] == 1 and out["pass"]
    with pytest.raises(ValueError, match="already claimed"):
        score.read(root, "total", now, lambda _d: {})


def scoreboards(monkeypatch, events_by_day):
    def games(day):
        return [{"id": key, "tip": f"{day}T23:00:00+00:00",
                 "event": {"status": {"type": {"completed": True}}, "competitions": [{"competitors": [
                     {"homeAway": "home", "score": "110"}, {"homeAway": "away", "score": "110"}]}]}}
                for key in events_by_day.get(day, [])]

    monkeypatch.setattr(fw, "scheduled_games", games)
    return lambda day: day


def test_read_waits_for_completed_games_not_recorded_ones(root, monkeypatch, tmp_path):
    monkeypatch.setattr(score, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(fw, "TARGET_GAMES", 2)
    for key in ("a", "postponed"):
        record(root, "total", key, "2027-01-02T22:00:00+00:00", status="PREDICTION", point=221.0, base_point=230.0)
    board = scoreboards(monkeypatch, {"2027-01-02": ["a"]})
    out = score.read(root, "total", datetime(2027, 1, 6, tzinfo=UTC), board)
    assert out["read"] is False and not (tmp_path / "claims").exists()


def test_a_game_replayed_on_another_date_is_unpaired(root, monkeypatch, tmp_path):
    monkeypatch.setattr(score, "CLAIMS", tmp_path / "claims")
    monkeypatch.setattr(fw, "TARGET_GAMES", 2)
    for key in ("a", "postponed"):
        record(root, "total", key, "2027-01-02T22:00:00+00:00", status="PREDICTION", point=221.0, base_point=230.0)
    board = scoreboards(monkeypatch, {"2027-01-02": ["a"], "2027-01-09": ["postponed"]})
    out = score.read(root, "total", datetime(2027, 2, 1, tzinfo=UTC), board)
    assert out["read"] and out["unpaired"] == {"rescheduled_after_record": 1} and not out["coverage_met"]


def predictions(count, candidate, base):
    rows = {}
    for i in range(count):
        rows[str(i)] = {"tip": f"2027-01-{i % 20 + 1:02d}T23:00:00+00:00", "status": "PREDICTION",
                        "point": candidate, "base_point": base}
    return rows


@pytest.mark.parametrize(("paired", "passes"), [(100, True), (91, True), (90, True), (89, False)])
def test_a_better_candidate_passes_from_90_percent_paired_coverage(paired, passes):
    rows = predictions(paired, 221.0, 230.0)
    finals = dict.fromkeys(map(str, range(100)), 220)
    out = score.summarise("total", rows, finals)
    assert out["paired"] == paired and out["mean_difference"] == pytest.approx(-9.0)
    assert out["coverage_met"] is passes and out["pass"] is passes
    assert out["unpaired_games"] == dict.fromkeys(sorted(set(finals) - set(rows)), "no_record")


def test_a_worse_candidate_fails():
    rows = predictions(100, 230.0, 221.0)
    out = score.summarise("total", rows, dict.fromkeys(rows, 220))
    assert out["mean_difference"] == pytest.approx(9.0) and not out["pass"]


def test_winner_is_scored_on_the_home_win_probability():
    rows = {"a": {"tip": "2027-01-05T23:00:00+00:00", "status": "PREDICTION", "point": 4.0, "base_point": 2.0,
                  "probability": 0.8, "base_probability": 0.6}}
    out = score.summarise("winner", rows, {"a": 7})
    assert out["mean_difference"] == pytest.approx(0.04 - 0.16)
    assert out["candidate"]["brier"] == pytest.approx(0.04)


@pytest.mark.parametrize("enabled", [False, True])
def test_pretip_worker_starts_the_logger_only_when_enabled(tmp_path, monkeypatch, enabled):
    from model_prediction import nba_pretip_capture_worker as worker

    work = tmp_path / "research" / "nba_dec26_accuracy_forward"
    work.mkdir(parents=True)
    if enabled:
        (work / "enabled").touch()
    launched = []
    monkeypatch.setattr(worker, "_in_memory_pressure_window", lambda _now: False)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda command, **_: launched.append(command))
    worker.start_dec26_forward_logger(SimpleNamespace(runtime_root=tmp_path, repo_root=tmp_path))
    assert len(launched) == int(enabled)
    if enabled:
        assert launched[0][-1] == "tick" and launched[0][-2].endswith("forward.py")


def test_pretip_worker_survives_a_logger_that_cannot_start(tmp_path, monkeypatch):
    from model_prediction import nba_pretip_capture_worker as worker

    work = tmp_path / "research" / "nba_dec26_accuracy_forward"
    work.mkdir(parents=True)
    (work / "enabled").touch()

    def refuse(*_args, **_kwargs):
        raise OSError("no processes left")

    monkeypatch.setattr(worker, "_in_memory_pressure_window", lambda _now: False)
    monkeypatch.setattr(worker.subprocess, "Popen", refuse)
    worker.start_dec26_forward_logger(SimpleNamespace(runtime_root=tmp_path, repo_root=tmp_path))
