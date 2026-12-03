"""NBA v10 research backfill parsers against recorded real payloads (quick-261120-nbf)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from model_prediction.data_sources.nba_backfill_box import parse_player_rows, parse_team_rows, trim_payload
from model_prediction.data_sources.nba_backfill_common import (
    american_to_implied,
    append_jsonl,
    resolve_out_root,
)
from model_prediction.data_sources.nba_backfill_odds import (
    correct_tr_line_date,
    movement_summary,
    restamp_movement,
    select_lines,
    trim_item,
    trim_movement,
)
from model_prediction.data_sources.nba_injury_report import parse_report, row_is_consistent
from model_prediction.features.nba_player_logs import parse_nba_player_boxscore

FIX = Path(__file__).parent / "fixtures" / "nba_v10"
BACKFILL = Path(__file__).resolve().parents[1] / "scripts" / "nba_v10_backfill"
TR_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z$")


def test_player_rows_are_a_superset_of_the_serving_parser() -> None:
    payload = json.loads((FIX / "espn_summary_400900029_trimmed.json").read_text(encoding="utf-8"))
    rows = parse_player_rows(payload, "400900029")
    legacy = parse_nba_player_boxscore(payload)
    assert sum(len(v) for v in legacy.values()) == len(rows) == 26
    by_id = {r["player_id"]: r for r in rows}
    for team, team_rows in legacy.items():
        for old in team_rows:
            new = by_id[old["player_id"]]
            assert new["team"] == team
            assert {k: new[k] for k in old} == old
    wiggins = by_id["3059319"]
    assert (wiggins["fgm"], wiggins["fga"], wiggins["fg3m"], wiggins["fg3a"]) == (8, 15, 1, 3)
    assert (wiggins["ftm"], wiggins["oreb"], wiggins["plus_minus"], wiggins["home_away"]) == (2, 1, 8, "away")


def test_team_rows_split_made_attempted_and_carry_score() -> None:
    payload = json.loads((FIX / "espn_summary_400900029_trimmed.json").read_text(encoding="utf-8"))
    teams = {r["team_abbreviation"]: r for r in parse_team_rows(payload, "400900029")}
    assert set(teams) == {"MIN", "DAL"}
    assert teams["MIN"]["fieldGoalsMade"] == 35 and teams["MIN"]["fieldGoalsAttempted"] == 80
    assert teams["MIN"]["points"] == sum(teams["MIN"]["linescores"]) == 87
    assert trim_payload({"boxscore": {}, "news": {}, "plays": []}) == {"boxscore": {}}


def test_odds_selection_open_close_and_no_american_prices() -> None:
    items = json.loads((FIX / "espn_odds_401585183.json").read_text(encoding="utf-8"))["items"]
    providers = [trim_item(it) for it in items]
    sel = select_lines(providers)
    # HOU at PHI 2024-01-15: books close PHI -7.5..-8.5, opens about -7.
    assert sel["close_home_spread"] == -8.0
    assert sel["open_home_spread_books"] == -7.0
    assert sel["n_books"] == 10  # live item and accuscore excluded
    assert 0.70 < sel["close_ml_devig_home"] < 0.80
    for p in providers:
        for key, value in p.items():
            if key.startswith("ml_implied") and value is not None:
                assert 0.0 < value < 1.0


def test_odds_2017_opening_provider() -> None:
    items = json.loads((FIX / "espn_odds_400900029.json").read_text(encoding="utf-8"))["items"]
    sel = select_lines([trim_item(it) for it in items])
    assert sel["opening_provider_home_spread"] == -1.5
    assert sel["opening_provider_total"] == 195.5
    assert sel["close_total"] == 197.5


def test_american_to_implied() -> None:
    assert american_to_implied(-110) == pytest.approx(0.52381, abs=1e-5)
    assert american_to_implied("+150") == pytest.approx(0.4)
    assert american_to_implied("") is None and american_to_implied(50) is None


@pytest.mark.parametrize(
    ("name", "n_rows", "header"),
    [
        ("Injury-Report_2021-11-01_05PM.pdf", 90, "11/01/21 05:30 PM"),
        ("Injury-Report_2024-03-23_11PM.pdf", 154, "03/23/24 11:30 PM"),
    ],
)
def test_injury_report_parses_both_layouts_fully(name: str, n_rows: int, header: str) -> None:
    report = parse_report(FIX / name)
    assert report.header_time_text == header
    assert len(report.rows) == n_rows
    assert report.unplaced == []
    assert all(row_is_consistent(r) for r in report.rows)


def test_injury_report_rows_content() -> None:
    old = parse_report(FIX / "Injury-Report_2021-11-01_05PM.pdf").rows
    assert old[0]["matchup"] == "CLE@CHA" and old[0]["team"] == "Charlotte Hornets"
    assert old[0]["player_name"] == "Kulboka, Arnoldas" and old[0]["reason"] == "G League - Two-Way"
    assert Counter(r["status"] for r in old)["NOT YET SUBMITTED"] == 6
    new = parse_report(FIX / "Injury-Report_2024-03-23_11PM.pdf").rows
    by_player = {r["player_name"]: r for r in new}
    # Three-line reason centred on its row; a reason wrapped across a page break.
    assert by_player["Anunoby, OG"]["reason"] == "Injury/Illness - Right Elbow; Injury Management"
    assert by_player["Okongwu, Onyeka"]["reason"] == "Injury/Illness - Left Big Toe; Injury Management"
    assert by_player["Smith Jr., Dennis"]["status"] == "Available"


def test_out_root_guard_refuses_live_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NBA_V10_ALLOW_ANY_ROOT", raising=False)
    with pytest.raises(SystemExit):
        resolve_out_root("E:/MP/data/historical")
    assert resolve_out_root("E:/MP/data/research/nba_v10/games").name == "games"


# ------------------------------------------------------------------ teamrankings movement clock (quick-261202-t3h)


def _load_script(name: str) -> ModuleType:
    """A backfill script by path, under a unique module name, without touching sys.path."""
    spec = importlib.util.spec_from_file_location(f"nba_v10_backfill_test_{name}", BACKFILL / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _item(stamp: str | None, line: float = 1.0) -> dict:
    return {"line_date_utc": stamp, "line": line}


@pytest.mark.parametrize(
    ("start", "raw", "expected"),
    [
        ("2019-01-05T00:30Z", "2019-01-05T06:10Z", "2019-01-04T22:10Z"),  # PST: 8 h
        ("2019-04-02T23:30Z", "2019-04-03T05:00Z", "2019-04-02T22:00Z"),  # PDT: 7 h
        ("2018-05-09T02:30Z", "2018-05-09T02:34Z", "2018-05-09T02:34Z"),  # before the shift instant
        ("2018-05-09T23:59Z", "2018-05-09T23:50Z", "2018-05-09T23:50Z"),
        ("2018-05-10T00:00Z", "2018-05-10T06:34Z", "2018-05-09T23:34Z"),  # May 9 in ET, shifted anyway
        ("2018-11-04T20:00Z", "2018-11-04T08:30Z", "2018-11-04T01:30Z"),  # still PDT at that instant
        ("2018-11-04T20:00Z", "2018-11-04T09:10Z", "2018-11-04T01:10Z"),  # PST
        ("2019-03-10T20:00Z", "2019-03-10T09:50Z", "2019-03-10T01:50Z"),  # spring-forward gap
        ("2019-03-10T20:00Z", "2019-03-10T10:10Z", "2019-03-10T03:10Z"),
        ("2023-06-13T00:30Z", "2023-06-13T06:00Z", "2023-06-12T23:00Z"),  # last verified window
    ],
)
def test_tr_clock_correction_table(start: str, raw: str, expected: str) -> None:
    corrected = correct_tr_line_date(raw, start)
    assert corrected == expected
    assert TR_STAMP.match(corrected)


def test_tr_clock_late_post_tip_stamp_becomes_pre_tip() -> None:
    start = "2019-01-05T00:30Z"
    items = restamp_movement([_item("2019-01-05T06:10Z")], start)
    assert items[0]["line_date_raw"] == "2019-01-05T06:10Z"
    assert items[0]["line_date_utc"] == "2019-01-04T22:10Z"
    assert movement_summary(items, start)["n_pre_tip"] == 1


def test_tr_clock_leaves_the_2016_17_in_game_entry_after_tip() -> None:
    start = "2016-12-02T00:30Z"
    items = restamp_movement([_item("2016-12-02T03:03Z")], start)
    assert items[0]["line_date_utc"] == "2016-12-02T03:03Z" > start
    assert movement_summary(items, start)["n_pre_tip"] == 0


def test_tr_clock_fails_closed_after_the_verified_window() -> None:
    start = "2023-10-25T23:30Z"
    items = restamp_movement([_item("2023-10-25T20:00Z"), _item("2023-10-25T19:00Z")], start)
    assert [i["line_date_utc"] for i in items] == [None, None]
    assert [i["line_date_raw"] for i in items] == ["2023-10-25T19:00Z", "2023-10-25T20:00Z"]
    assert movement_summary(items, start)["n_pre_tip"] == 0
    assert correct_tr_line_date("2023-07-01T00:00Z", "2023-07-01T00:00Z") is None


@pytest.mark.parametrize("start", [None, "", "not-a-time", "2019-01-05T00:30"])
def test_tr_clock_fails_closed_on_an_unusable_event_start(start: str | None) -> None:
    assert correct_tr_line_date("2019-01-05T06:10Z", start) is None


@pytest.mark.parametrize(
    "raw", [None, "", "2019-01-05T06:10:00Z", "2019-01-05 06:10", "2019-1-5T6:10Z", "2019-13-05T06:10Z"]
)
def test_tr_clock_fails_closed_on_an_unusable_stamp_in_the_window(raw: str | None) -> None:
    assert correct_tr_line_date(raw, "2019-01-05T00:30Z") is None


@pytest.mark.parametrize("raw", [None, "", "2016-12-02 03:03", "2016-12-02T03:03:00Z", "2016-13-02T03:03Z"])
def test_tr_clock_fails_closed_on_an_unusable_stamp_before_the_shift(raw: str | None) -> None:
    # A space-separated stamp sorts before "T", so passing it through would count a post-tip row as pre-tip.
    assert correct_tr_line_date(raw, "2016-12-02T00:30Z") is None


def test_tr_clock_fall_back_reorders_by_corrected_time() -> None:
    items = restamp_movement(
        [_item("2018-11-04T08:30Z", 1.0), _item("2018-11-04T09:10Z", 2.0)], "2018-11-05T00:00Z"
    )
    assert [i["line_date_utc"] for i in items] == ["2018-11-04T01:10Z", "2018-11-04T01:30Z"]
    assert [i["line"] for i in items] == [2.0, 1.0]


def test_tr_clock_restamp_is_idempotent_and_handles_legacy_rows() -> None:
    start = "2019-01-05T00:30Z"
    legacy = [{"line_date_utc": "2019-01-05T06:10Z", "line": 1.5, "home_implied": 0.52}]
    once = restamp_movement(legacy, start)
    assert restamp_movement(once, start) == once
    fresh = trim_movement({"items": [{"lineDate": "2019-01-05T06:10Z", "line": "1.5"}]}, start)
    assert (fresh[0]["line_date_utc"], fresh[0]["line_date_raw"]) == (
        once[0]["line_date_utc"],
        once[0]["line_date_raw"],
    )
    assert legacy[0]["line_date_utc"] == "2019-01-05T06:10Z"  # the input is not mutated


def test_tr_clock_tracer_from_provider_payload_to_provenance(tmp_path: Path) -> None:
    start = "2019-01-05T00:30Z"
    payload = {
        "items": [
            {"lineDate": "2019-01-05T06:10Z", "line": "2.5", "homeOdds": "-110", "awayOdds": "-110",
             "overOdds": "+100", "underOdds": "-120"},
        ]
    }  # fmt: skip
    items = trim_movement(payload, start)
    assert items[0]["line_date_utc"] == "2019-01-04T22:10Z"
    assert items[0]["line_date_raw"] == "2019-01-05T06:10Z"
    assert items[0]["home_implied"] == pytest.approx(0.52381, abs=1e-5)
    assert all(0.0 < v < 1.0 for k, v in items[0].items() if k.endswith("_implied"))
    summary = movement_summary(items, start)
    assert summary["n_pre_tip"] == 1
    record = {
        "event_id": "t1",
        "season_year": 2019,
        "event_start_utc": start,
        "fetched_at_utc": "2026-11-21T00:00:00Z",
        "selected": {
            "n_books": 0,
            "close_home_spread": None,
            "close_total": None,
            "close_ml_devig_home": None,
            "open_home_spread_books": None,
            "opening_provider_home_spread": None,
        },
        "tr_spread_movement": items,
        "tr_spread_summary": summary,
    }
    append_jsonl(tmp_path / "espn_odds" / "espn_lines.jsonl", [record])
    prov = _load_script("provenance").espn_odds(tmp_path)
    season = prov["per_season"]["2018-19"]
    assert season["tr_spread_pre_tip"] == 1
    assert season["tr_stamps_shifted"] >= 1
    assert season["tr_stamps_unverified"] == 0
    assert "line_date_raw" in prov["semantics"]


# ------------------------------------------------------------------ archive migration (synthetic root only)

_SELECTED = {
    "n_books": 0,
    "close_home_spread": -2.5,
    "close_total": None,
    "close_ml_devig_home": None,
    "open_home_spread_books": None,
    "opening_provider_home_spread": None,
}


def _legacy_record(eid: str, season: int, start: str, stamps: list[str] | None) -> dict:
    """A pre-fix archive row: the provider lineDate sits in line_date_utc, summaries computed on it."""
    record = {
        "event_id": eid,
        "season_year": season,
        "season_type": "regular-season",
        "event_start_utc": start,
        "away_team": "A",
        "home_team": "H",
        "fetched_at_utc": "2026-11-21T00:00:00Z",
        "selected": _SELECTED,
    }
    if stamps is None:
        return record
    for market in ("spread", "total"):
        items = [
            {"line_date_utc": s, "line": 2.5 + i, "home_implied": 0.52, "away_implied": 0.52,
             "over_implied": None, "under_implied": None}
            for i, s in enumerate(stamps)
        ]  # fmt: skip
        record[f"tr_{market}_movement"] = items
        record[f"tr_{market}_movement_status"] = 200
        record[f"tr_{market}_summary"] = movement_summary(items, start)
    return record


def _fixture_root(root: Path, records: list[dict]) -> tuple[Path, str]:
    archive = root / "espn_odds" / "espn_lines.jsonl"
    append_jsonl(archive, records)
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def _migration_records() -> list[dict]:
    return [
        _legacy_record("a", 2024, "2023-11-01T23:30Z", None),
        _legacy_record("b", 2017, "2016-12-02T00:30Z", ["2016-12-01T20:00Z", "2016-12-02T03:03Z"]),
        _legacy_record("c", 2019, "2019-01-05T00:30Z", ["2019-01-04T23:00Z", "2019-01-05T06:10Z"]),
    ]


def test_clockfix_migration_corrects_once_and_keeps_the_original(tmp_path: Path) -> None:
    mig = _load_script("clockfix_261202")
    archive, sha = _fixture_root(tmp_path, _migration_records())
    original = archive.read_bytes()
    lines = original.splitlines(keepends=True)
    terminator = lines[0][len(lines[0].rstrip(b"\r\n")) :]
    report = tmp_path / "report.json"

    assert mig.run(tmp_path, expected_sha=sha, report=report) == 0

    backup = archive.with_name("espn_lines.pre_clockfix.jsonl")
    assert backup.read_bytes() == original
    new_lines = archive.read_bytes().splitlines(keepends=True)
    assert len(new_lines) == len(lines)
    assert all(line.endswith(terminator) for line in new_lines)
    assert new_lines[0] == lines[0]
    old = [json.loads(line) for line in lines]
    new = [json.loads(line) for line in new_lines]
    assert [r["event_id"] for r in new] == ["a", "b", "c"]
    for market in ("spread", "total"):
        key, summary = f"tr_{market}_movement", f"tr_{market}_summary"
        assert all("line_date_raw" in item for item in new[1][key])
        assert [i["line_date_utc"] for i in new[1][key]] == [i["line_date_utc"] for i in old[1][key]]
        assert new[1][summary] == old[1][summary]
        assert [i["line_date_utc"] for i in new[2][key]] == ["2019-01-04T15:00Z", "2019-01-04T22:10Z"]
        assert (old[2][summary]["n_pre_tip"], new[2][summary]["n_pre_tip"]) == (1, 2)
    assert (tmp_path / "espn_odds" / "PROVENANCE.json").is_file()
    assert list(tmp_path.rglob("PROVENANCE.json")) == [tmp_path / "espn_odds" / "PROVENANCE.json"]
    assert not list(tmp_path.rglob("*.tmp"))
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["sha_before"] == sha
    assert payload["sha_after"] == hashlib.sha256(archive.read_bytes()).hexdigest() != sha
    assert (payload["n_records"], payload["n_byte_identical"], payload["n_fail_closed_items"]) == (3, 1, 0)

    stamps = (archive.stat().st_mtime_ns, (tmp_path / "espn_odds" / "PROVENANCE.json").stat().st_mtime_ns)
    migrated, kept = archive.read_bytes(), backup.stat().st_mtime_ns
    first_report = report.read_bytes()
    assert mig.run(tmp_path, expected_sha=sha, report=report) == 0
    assert report.read_bytes() == first_report  # a rerun must not erase the record of the real migration
    assert archive.read_bytes() == migrated
    assert (
        archive.stat().st_mtime_ns,
        (tmp_path / "espn_odds" / "PROVENANCE.json").stat().st_mtime_ns,
    ) == stamps
    assert backup.read_bytes() == original and backup.stat().st_mtime_ns == kept


def test_clockfix_migration_refuses_an_unexpected_input(tmp_path: Path) -> None:
    mig = _load_script("clockfix_261202")
    archive, _sha = _fixture_root(tmp_path, _migration_records())
    original = archive.read_bytes()
    assert mig.run(tmp_path, expected_sha="0" * 64) == 2
    assert archive.read_bytes() == original
    assert not archive.with_name("espn_lines.pre_clockfix.jsonl").exists()


def test_clockfix_migration_refuses_a_corrupted_backup(tmp_path: Path) -> None:
    mig = _load_script("clockfix_261202")
    archive, sha = _fixture_root(tmp_path, _migration_records())
    original = archive.read_bytes()
    backup = archive.with_name("espn_lines.pre_clockfix.jsonl")
    backup.write_bytes(original[:-5])
    assert mig.run(tmp_path, expected_sha=sha) == 2
    assert archive.read_bytes() == original and backup.read_bytes() == original[:-5]
    assert not list(tmp_path.rglob("PROVENANCE.json"))


def test_clockfix_migration_verification_failure_leaves_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mig = _load_script("clockfix_261202")
    archive, sha = _fixture_root(tmp_path, _migration_records())
    original = archive.read_bytes()
    real = mig.restamp_movement

    def tampered(items: list[dict], start: str) -> list[dict]:
        out = real(items, start)
        out[0]["line"] += 0.5
        return out

    monkeypatch.setattr(mig, "restamp_movement", tampered)
    assert mig.run(tmp_path, expected_sha=sha) == 3
    assert "item multiset differs" in capsys.readouterr().out
    assert archive.read_bytes() == original
    assert not list(tmp_path.rglob("*.tmp"))


def test_clockfix_migration_fails_closed_rather_than_nulling_stamps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mig = _load_script("clockfix_261202")
    records = [*_migration_records(), _legacy_record("bad", 2019, "unknown", ["2019-01-04T23:00Z"])]
    archive, sha = _fixture_root(tmp_path, records)
    original = archive.read_bytes()
    assert mig.run(tmp_path, expected_sha=sha) == 3
    out = capsys.readouterr().out
    assert "fail-closed gate" in out and "'bad'" in out
    assert archive.read_bytes() == original
    assert not list(tmp_path.rglob("*.tmp"))
