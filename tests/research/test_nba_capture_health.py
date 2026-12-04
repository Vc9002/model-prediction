import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "nba_capture_health", REPO / "scripts" / "nba_research" / "capture_health.py"
)
health = importlib.util.module_from_spec(spec)
sys.modules["nba_capture_health"] = health
spec.loader.exec_module(health)

AS_OF = datetime(2026, 12, 8, 15, tzinfo=UTC)
TIP = datetime(2026, 12, 8, 1, tzinfo=UTC)  # 12-07 ET
LOOKBACK = timedelta(days=3)


def listing(event_id, tip=TIP, season_type="regular-season", off=False):
    return health.logodds.Listed(event_id, tip, season_type, 2027, "STD", off)


def record(event_id, tip=TIP, lead=60, reason=None, report_age=5):
    variant = {"margin": 1.0, "total": 220.0}
    fetched = tip - timedelta(minutes=lead + report_age)
    return {
        "injury_report": {"fetched_at_utc": fetched.isoformat()},
        "event_id": event_id,
        "event_start_utc": tip.isoformat(),
        "observed_at_utc": (tip - timedelta(minutes=lead)).isoformat(),
        "artifact_hash": health.injury.ARTIFACT_HASH,
        "reason": reason,
        "variants": {"avail": variant, "exavail": variant},
        "consensus": {"spread": {"mean": 2.0}, "total": {"mean": 221.0}},
    }


def coverage(records, listed):
    return health.injury_coverage(records, listed, AS_OF, LOOKBACK)


def test_every_game_with_a_usable_record_is_quiet():
    out = coverage([record("a"), record("b")], [listing("a"), listing("b")])
    assert out["problems"] == []
    assert out["games_by_date"] == {"2026-12-07": {"USABLE": 2}}


def test_a_listed_game_the_capture_never_logged_is_reported():
    out = coverage([record("a")], [listing("a"), listing("b")])
    assert out["problems"] == ["2026-12-07: 1 of 2 games have no record in the pre-tip window"]


def test_records_only_outside_the_lead_window_are_a_gap():
    out = coverage([record("a", lead=300)], [listing("a")])
    assert out["problems"] == ["2026-12-07: 1 of 1 games have no record in the pre-tip window"]


STALE = "NO_CALL_BOX_FEED_STALE"


def slate(usable, unusable, tip=TIP, prefix="g"):
    records = [record(f"{prefix}{i}", tip=tip) for i in range(usable)]
    records += [record(f"{prefix}x{i}", tip=tip, reason=STALE) for i in range(unusable)]
    listed = [listing(r["event_id"], tip=tip) for r in records]
    return records, listed


def test_one_unfiled_report_is_quiet_even_alone_on_its_date() -> None:
    assert coverage(*slate(1, 1))["problems"] == []
    assert coverage(*slate(0, 1))["problems"] == []


def test_half_a_date_unusable_is_reported() -> None:
    assert coverage(*slate(2, 2))["problems"] == ["2026-12-07: only 2 of 4 games have a usable record"]


def dates(*slates):
    """One (usable, unusable) pair per game date, oldest first, ending on TIP."""
    records, listed = [], []
    for back, (usable, unusable) in enumerate(reversed(slates)):
        more_records, more_listed = slate(usable, unusable, tip=TIP - timedelta(days=back), prefix=f"d{back}")
        records, listed = records + more_records, listed + more_listed
    return records, listed


def test_a_steady_partial_loss_is_reported_within_a_few_dates_of_starting() -> None:
    healthy = (10, 0)
    records, listed = dates((3, 0), (6, 4), (6, 4))
    out = health.injury_coverage(records, listed, AS_OF, health.LOOKBACK)
    assert out["problems"] == ["2026-12-05 to 2026-12-06: 4 of 13 games have no usable record"]
    records, listed = dates(healthy, healthy, (9, 1))
    assert health.injury_coverage(records, listed, AS_OF, health.LOOKBACK)["problems"] == []


def test_a_usable_record_on_an_old_or_unrecorded_injury_report_is_reported() -> None:
    old = record("a", report_age=600)
    unrecorded = record("b")
    unrecorded["injury_report"] = None
    out = coverage([old, unrecorded, record("c")], [listing("a"), listing("b"), listing("c")])
    assert out["stale_report_games_by_date"] == {"2026-12-07": 2}
    assert len(out["problems"]) == 1


def test_the_report_age_is_judged_on_the_record_the_scorer_would_use() -> None:
    out = coverage([record("a", lead=110, report_age=600), record("a", lead=40)], [listing("a")])
    assert out["problems"] == []


def test_play_in_and_playoff_games_count() -> None:
    for label in ("play-in-season", "post-season"):
        out = coverage([], [listing("a", season_type=label)])
        assert out["problems"] == ["2026-12-07: 1 of 1 games have no record in the pre-tip window"]


def test_games_that_are_off_old_untipped_or_exhibitions_are_ignored() -> None:
    all_star = health.logodds.Listed("star", TIP, "regular-season", 2027, "ALLSTAR", False)
    listed = [
        listing("off", off=True),
        all_star,
        listing("pre", season_type="preseason"),
        listing("old", tip=AS_OF - timedelta(days=4)),  # in the cohort, before the 3-day window
        listing("later", tip=AS_OF + timedelta(hours=5)),
    ]
    out = coverage([], listed)
    assert out["games_by_date"] == {}
    assert out["problems"] == []


def test_the_window_starts_at_midnight_eastern() -> None:
    # three days before AS_OF is 12-05 10:00 ET; that date's 01:00 ET game is still inside the window
    out = coverage([], [listing("a", tip=datetime(2026, 12, 5, 6, tzinfo=UTC))])
    assert out["games_by_date"] == {"2026-12-05": {"NO_LOG_RECORD": 1}}


def files(missing=(), empty=(), calendar=(), listed=()):
    return health.finals_and_files([], list(listed), list(missing), list(empty), set(calendar), AS_OF)


def test_every_overdue_final_since_the_history_start_is_reported() -> None:
    out = files(
        listed=[
            listing("a", tip=datetime(2026, 11, 16, 1, tzinfo=UTC)),
            listing("b", tip=AS_OF - timedelta(hours=20)),
        ]
    )
    assert out["overdue_finals"] == {"2026-11-15": 1}
    assert out["problems"] == ["2026-11-15: 1 games without a stored final after 48 hours"]


def test_missing_files_and_empty_calendar_dates_are_reported_but_off_days_are_not() -> None:
    out = files(
        missing=["2026-12-05"],
        empty=["2026-11-26", "2026-11-27", "2026-12-08"],
        calendar=["2026-11-27", "2026-12-08", "2026-12-25"],  # 12-08 is today: too early to judge
    )
    assert out["problems"] == [
        "2026-12-05: scoreboard file missing or unreadable",
        "2026-11-27: scoreboard lists no games but the season calendar has the date",
    ]


def test_an_empty_date_past_the_end_of_the_calendar_is_reported() -> None:
    out = files(empty=["2026-12-06"], calendar=["2026-11-27"])
    assert out["problems"] == ["2026-12-06: scoreboard lists no games but the season calendar has the date"]


def test_the_calendar_comes_from_the_newest_readable_scoreboard(tmp_path) -> None:
    for day, body in {
        "2026-12-01": '{"leagues": [{"calendar": ["2026-12-01T08:00Z"]}]}',
        "2026-12-02": '{"leagues": [{"calendar": ["2026-12-02T08:00Z", "2026-12-25T08:00Z"]}]}',
        "2026-12-03": "not json",
    }.items():
        (tmp_path / day).mkdir()
        (tmp_path / day / "scores_nba.json").write_text(body, encoding="utf-8")
    days = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    assert health.season_calendar(tmp_path, days) == {"2026-12-02", "2026-12-25"}


def test_the_command_never_reaches_either_tests_read_path(monkeypatch, tmp_path, capsys):
    def spent(*_args, **_kwargs):
        raise AssertionError("a health check must not build a test report")

    monkeypatch.setattr(health.injury, "build", spent)
    monkeypatch.setattr(health.logodds, "build", spent)
    monkeypatch.setattr(health.logodds, "predictions", spent)
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(tmp_path / "runtime"))
    game = health.logodds.canary_games()[0]
    monkeypatch.setattr(health.FeatureStore, "load_games", lambda self, sport: [game])
    monkeypatch.setattr(health, "utc_now", lambda: AS_OF)

    assert health.main(["--data-root", str(tmp_path / "data")]) == 1
    printed = capsys.readouterr().out
    assert '"status": "LOOK"' in printed
    assert "log not found" in printed


def test_the_command_reports_ok_when_every_listed_game_was_captured(monkeypatch, tmp_path, capsys):
    event = {
        "id": "a",
        "date": TIP.isoformat(),
        "season": {"slug": "regular-season", "year": 2027},
        "competitions": [
            {"type": {"abbreviation": "STD"}, "status": {"type": {"state": "post", "completed": True}}}
        ],
    }
    raw = tmp_path / "data" / "raw" / "nba"
    for day in health.logodds._days(health.logodds.GAP_CHECK_FROM, AS_OF.astimezone(health.EASTERN).date()):
        events = [event] if day == "2026-12-07" else []
        body = {"events": events, "leagues": [{"calendar": ["2026-12-07T08:00Z"]}]}
        (raw / day).mkdir(parents=True)
        (raw / day / "scores_nba.json").write_text(json.dumps(body), encoding="utf-8")
    runtime = tmp_path / "runtime"
    log = runtime / "research" / "nba_v10_forward" / "player_log.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps(record("a")) + "\n", encoding="utf-8")
    final = health.logodds.GameRecord(
        event_id="a", event_start_utc=TIP.isoformat(), league="NBA", away_team="A", home_team="H",
        away_score=100, home_score=110, season_type="regular-season", season_year=2027,
    )  # fmt: skip
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(runtime))
    monkeypatch.setattr(health.FeatureStore, "load_games", lambda self, sport: [final])
    monkeypatch.setattr(health, "utc_now", lambda: AS_OF)

    code = health.main(["--data-root", str(tmp_path / "data")])
    printed = json.loads(capsys.readouterr().out)
    assert (code, printed["status"]) == (0, "OK")
    assert printed["injury_capture"]["games_by_date"] == {"2026-12-07": {"USABLE": 1}}
    assert "110" not in json.dumps(printed)
