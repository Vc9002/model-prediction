"""Scorer of the NBA moneyline forward rule (study section 8.5): serving parity, refusals, one read.

Every game here is synthetic, so every result is fabricated.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from model_prediction.features.base import FeatureStore, GameRecord
from model_prediction.learned_forward import build_learned_moneyline_slate

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "nba_ml_rule85_report", REPO / "scripts" / "nba_research" / "ml_rule85" / "report.py"
)
r85 = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = r85
_SPEC.loader.exec_module(r85)

MODELS = r85.load_models()
SMALL_MIN = 40
AS_OF = datetime(2026, 12, 20, 17, tzinfo=UTC)
A1_AS_OF = "2026-12-11T15:00:00+00:00"


def _game(event_id: str, start: datetime, home: int, away: int, margin: int, **extra) -> GameRecord:
    fields = {"season_type": "regular-season", "season_year": 2027, "competition_type": "STD", **extra}
    return GameRecord(
        event_id=event_id,
        event_start_utc=start.isoformat(),
        league="NBA",
        home_team=f"T{home}",
        away_team=f"T{away}",
        home_score=110 + max(margin, 0),
        away_score=110 + max(-margin, 0),
        **fields,
    )


def _season(prefix: str, first: date, days: int, per_day: int) -> list[GameRecord]:
    """Eight teams of fixed strength (T0 best), so ratings spread far enough to reach the top band."""
    out = []
    for d in range(days):
        for slot in range(per_day):
            i = d * per_day + slot
            home = (i * 3 + slot) % 8
            away = (home + 1 + i % 7) % 8
            margin = (away - home) * 4 + (3 if i % 5 else -2)
            start = datetime.combine(first + timedelta(days=d), datetime.min.time(), tzinfo=UTC)
            out.append(
                _game(f"{prefix}{i:04d}", start + timedelta(hours=23, minutes=slot), home, away, margin or 1)
            )
    return out


WARMUP = _season("w", date(2026, 10, 20), 40, 4)  # 10-20 to 11-28
COHORT = _season("c", date(2026, 11, 29), 18, 4)  # 11-29 to 12-16


def _event(game: GameRecord, *, completed: bool = True, state: str = "post", neutral: bool = False) -> dict:
    return {
        "id": game.event_id,
        "date": game.event_start_utc,
        "season": {"slug": game.season_type, "year": game.season_year},
        "competitions": [
            {
                "type": {"abbreviation": game.competition_type},
                "status": {"type": {"state": state, "completed": completed}},
                "neutralSite": neutral,
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": game.home_team}},
                    {"homeAway": "away", "team": {"displayName": game.away_team}},
                ],
            }
        ],
    }


def _write_data(
    root: Path,
    games: Sequence[GameRecord],
    listed: Sequence[GameRecord] | None = None,
    neutral: Sequence[str] = (),
) -> None:
    processed = root / "data" / "processed" / "nba"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "games.jsonl").write_text(
        "".join(json.dumps(asdict(g)) + "\n" for g in games), encoding="utf-8"
    )
    by_day: dict[str, list] = {d: [] for d in r85.fwd._days(date(2026, 10, 20), AS_OF.date())}
    for game in games if listed is None else listed:
        by_day[r85.fwd._day(game.start)].append(_event(game, neutral=game.event_id in neutral))
    for day, events in by_day.items():
        target = root / "data" / "raw" / "nba" / day
        target.mkdir(parents=True, exist_ok=True)
        (target / "scores_nba.json").write_text(json.dumps({"events": events}), encoding="utf-8")


def _write_ledger(path: Path, rows: Sequence[dict]) -> Path:
    columns = [
        "pick_id",
        "event_id",
        "model_id",
        "model_artifact_hash",
        "event_start_utc",
        "created_at_utc",
        "selection",
        "model_probability",
        "ledger_tier",
        "market_type",
        "result",
    ]
    path.unlink(missing_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(f"create table ledger_records ({', '.join(columns)})")
    connection.executemany(
        f"insert into ledger_records values ({', '.join('?' * len(columns))})",
        [[row[c] for c in columns] for row in rows],
    )
    connection.commit()
    connection.close()
    return path


def _row(game: GameRecord, model_id: str, p_home: float, hours_before: float = 2, **extra) -> dict:
    away = p_home < 0.5
    return {
        "pick_id": f"{game.event_id}-{model_id}-{hours_before}",
        "event_id": game.event_id,
        "model_id": model_id,
        "model_artifact_hash": r85.ARTIFACT_HASHES[model_id],
        "event_start_utc": game.event_start_utc,
        "created_at_utc": (game.start - timedelta(hours=hours_before)).isoformat(),
        "selection": "away" if away else "home",
        "model_probability": round(1 - p_home if away else p_home, 6),
        "ledger_tier": "flat",
        "market_type": "moneyline",
        "result": "SENTINEL",
        **extra,
    }


def _served(games: Sequence[GameRecord]) -> list[dict]:
    replayed = r85.replay(games, "2026-12-19", MODELS)
    return [_row(g, m, replayed[g.event_id][m]) for g in games if g.event_id in replayed for m in r85.MODELS]


def _run_git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t.invalid", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A throwaway checkout with real git, synthetic games, a synthetic ledger and a log-odds read."""
    monkeypatch.setattr(r85, "REPO", tmp_path)
    monkeypatch.setattr(r85, "MIN_GAMES", SMALL_MIN)
    monkeypatch.setattr(r85, "MIN_HISTORY_TO_STUDY_END", len(WARMUP))
    monkeypatch.setattr(r85, "DEFAULT_LEDGER", tmp_path / "ledger.db")
    monkeypatch.setattr(r85, "utc_now", lambda: AS_OF)
    for rel in (
        r85.SCRIPT_REL,
        r85.STUDY_SPEC_REL,
        r85.STUDY_STAMP_REL,
        r85.STUDY_DOC_REL,
        "scripts/nba_research/ml_logodds_fwd/report.py",
        *(f"config/models/{m}.json" for m in r85.MODELS),
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, tmp_path / rel)
    for rel, text in (
        (r85.NOTE_REL, r85.spec_hash()),
        (r85.A1_RESULT_REL, json.dumps({"status": "READ", "as_of": A1_AS_OF})),
        ("src/model_prediction/placeholder.py", "X = 1\n"),
        (".gitignore", "data/\nledger.db\n"),
    ):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    _write_data(tmp_path, WARMUP + COHORT)
    _write_ledger(tmp_path / "ledger.db", _served(WARMUP + COHORT))
    _run_git(tmp_path, "init", "-q", "-b", "main")
    _run_git(tmp_path, "add", "-A")
    _run_git(tmp_path, "commit", "-q", "-m", "pin")
    return tmp_path


def _read(root: Path) -> dict:
    return r85.read(root / "data", root / "ledger.db")


def _status(root: Path) -> dict:
    return r85.status(root / "data", root / "ledger.db")


def _marker(root: Path) -> Path:
    return root / ".git" / r85.MARKER_NAME


def _assert_nothing_spent(root: Path) -> None:
    assert not (root / r85.READ_LOG_REL).exists() and not (root / r85.RESULT_REL).exists()
    assert not _marker(root).exists()
    assert not list((root / r85.RESULT_REL).parent.glob("write_probe*"))


def _refused(root: Path, match: str) -> None:
    with pytest.raises(SystemExit, match=match):
        _read(root)
    _assert_nothing_spent(root)


def _forbid_scoring(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise AssertionError("a probability was set against a result")

    for name in ("outcomes", "statistics", "rehearse"):  # nothing may reach any of them
        monkeypatch.setattr(r85, name, boom)
    for name in ("metrics", "calibration_line", "ece", "favorite_reliability", "paired_block_bootstrap"):
        monkeypatch.setattr(r85.study, name, boom)


# ------------------------------------------------------------------ pins and parity


def test_pins_match_the_artifacts_the_study_spec_and_the_note() -> None:
    spec = json.loads((REPO / r85.STUDY_SPEC_REL).read_text(encoding="utf-8"))
    assert spec["ids"] == {
        "A": r85.CHALLENGERS[0],
        "B": r85.CHALLENGERS[1],
        "champion_reference": r85.CHAMPION,
    }
    rule = spec["forward_rule_descriptive_only"]
    assert "after 2026-11-28" in rule["window"] and "400" in rule["when"] and r85.MIN_GAMES == 400
    assert spec["comparison"]["bootstrap"]["draws"] == r85.study.BOOTSTRAP_DRAWS
    assert spec["comparison"]["bootstrap"]["seed"] == r85.study.BOOTSTRAP_SEED
    stamp = (REPO / r85.STUDY_STAMP_REL).read_text(encoding="utf-8").split()[0]
    assert r85.file_digest(REPO / r85.STUDY_SPEC_REL) == stamp == r85.STUDY_SPEC_SHA256
    assert r85.spec_hash() in (REPO / r85.NOTE_REL).read_text(encoding="utf-8")
    for model_id, frozen in r85.HOLDOUT_FROZEN.items():
        if model_id == r85.CHAMPION:
            continue
        recorded = MODELS[model_id].qualification
        assert frozen["brier"] == pytest.approx(recorded["brier_score"], abs=1e-6)
        assert frozen["log_loss"] == pytest.approx(recorded["log_loss"], abs=1e-6)
        champion = r85.HOLDOUT_FROZEN[r85.CHAMPION]
        assert champion["brier"] == pytest.approx(
            recorded["brier_score"] - recorded["holdout_brier_vs_v5"]["delta"], abs=1e-6
        )


def test_canary_matches_this_code_and_sees_a_change(monkeypatch) -> None:
    assert r85.canary_ok(MODELS)
    band = r85.canary_values(MODELS)[-1]
    assert band[2] > band[0]  # the fixed input sits in the top band, so the stretch is exercised
    monkeypatch.setitem(r85.CANARY_BAND_INPUT, "elo_probability", 0.96)
    assert not r85.canary_ok(MODELS)


@pytest.mark.parametrize("model_id", r85.MODELS)
def test_replay_equals_the_serving_slate(tmp_path, model_id) -> None:
    day = date(2026, 12, 20)
    tip = datetime(2026, 12, 20, 23, tzinfo=UTC)
    history = WARMUP + COHORT
    slate = [
        _game(f"s{i}", tip + timedelta(minutes=i), home, away, 7)
        for i, (home, away) in enumerate([(0, 7), (7, 0), (3, 4), (5, 2)])
    ]
    _write_data(tmp_path, history, listed=[])

    class Client:
        def scoreboard(self, _league, _date):
            return {"events": [_event(g, completed=False, state="pre") for g in slate]}

    candidates, skipped, _ = build_learned_moneyline_slate(
        sport="nba",
        game_date=day.isoformat(),
        store=FeatureStore(tmp_path / "data"),
        client=Client(),
        artifact_path=REPO / "config" / "models" / f"{model_id}.json",
        observed_at=tip - timedelta(hours=5),
    )
    assert not skipped and len(candidates) == len(slate)
    # The replay sees the same games once they have (fabricated) finals.
    replayed = r85.replay(history + slate, day.isoformat(), MODELS)
    for candidate in candidates:
        served = candidate.model_input_snapshot["served_home_probability"]
        assert replayed[candidate.event_id][model_id] == pytest.approx(served, abs=1e-12)
    if model_id == "nba-elo-topband-v5.1":
        plain = [replayed[g.event_id][r85.CHAMPION] for g in slate]
        stretched = [replayed[g.event_id][model_id] for g in slate]
        assert max(abs(a - b) for a, b in zip(plain, stretched, strict=True)) > 0.01


def test_replay_returns_no_outcome_and_sees_only_earlier_dates() -> None:
    games = WARMUP + COHORT
    before = r85.replay(games, "2026-12-16", MODELS)
    last = [g for g in games if r85.fwd._day(g.start) == "2026-12-16"]
    flipped = [
        replace(g, home_score=g.away_score, away_score=g.home_score) if g in last else g for g in games
    ]
    assert r85.replay(flipped, "2026-12-16", MODELS) == before
    assert set(before[last[0].event_id]) == {"date", *r85.MODELS}


# ------------------------------------------------------------------ population, sample, parity


def test_population_and_exclusion_reasons() -> None:
    start = datetime(2026, 12, 1, 23, tzinfo=UTC)
    games = [
        _game("old", datetime(2026, 11, 28, 23, tzinfo=UTC), 0, 1, 5),
        _game("late", datetime(2026, 11, 29, 4, tzinfo=UTC), 0, 1, 5),  # 11-28 in Eastern time
        _game("in", start, 0, 1, 5),
        _game("cup", start, 2, 3, 5, competition_type="CC"),
        _game("playin", start, 4, 5, 5, season_type="play-in-season"),
        _game("allstar", start, 6, 7, 5, competition_type="ALLSTAR"),
        _game("nextyear", start, 0, 2, 5, season_year=2028),
    ]
    listed = [
        r85.fwd.Listed("pending", start, "regular-season", 2027, "STD", False),
        r85.fwd.Listed("off", start, "regular-season", 2027, "STD", True),
        r85.fwd.Listed("future", AS_OF + timedelta(days=1), "regular-season", 2027, "STD", False),
    ]
    settled, unsettled, excluded = r85.population(games, listed, AS_OF)
    assert [g.event_id for g in settled] == ["cup", "in"]
    assert [g.event_id for g in unsettled] == ["pending"]
    assert excluded == {
        "NOT_REGULAR_SEASON": 1,
        "ALL_STAR_OR_EXHIBITION": 1,
        "OTHER_SEASON_YEAR": 1,
        "POSTPONED_OR_CANCELED": 1,
    }


def test_sample_needs_both_triggers_and_does_not_move_with_the_run_date(monkeypatch) -> None:
    monkeypatch.setattr(r85, "MIN_GAMES", SMALL_MIN)
    settled, _, _ = r85.population(COHORT, [], AS_OF)
    assert r85.sample_of(settled, None) is None
    assert r85.sample_of(settled[: SMALL_MIN - 1], "2026-12-11") is None
    sample, cut = r85.sample_of(settled, "2026-12-11")
    assert cut == "2026-12-10" and len(sample) == 48 and sample[-1].day == cut
    assert r85.sample_of(settled[:52], "2026-12-11") == (sample, cut)
    # An early log-odds read: the sample runs to the end of the date of game 40.
    sample, cut = r85.sample_of(settled, "2026-12-02")
    assert cut == settled[SMALL_MIN - 1].day == "2026-12-08" and len(sample) == SMALL_MIN


def test_parity_uses_the_latest_pre_tip_row_and_names_mismatches() -> None:
    games = WARMUP + COHORT[:8]
    replayed = r85.replay(games, "2026-12-01", MODELS)
    sample, _, _ = r85.population(COHORT[:8], [], AS_OF)
    a, b, c, d = COHORT[:4]
    champion = r85.CHAMPION
    rows = [
        _row(a, champion, 0.01, hours_before=20),  # superseded by the later row
        _row(a, champion, replayed[a.event_id][champion]),
        _row(a, champion, 0.99, hours_before=-1),  # written after tip
        _row(b, champion, replayed[b.event_id][champion] + 0.002),
        _row(c, champion, replayed[c.event_id][champion] - 0.001),
        _row(d, champion, 0.5, model_artifact_hash="other"),
    ]
    out = r85.parity(replayed, rows, sample, {c.event_id})[champion]
    assert (out["compared"], out["matched"]) == (3, 1)
    assert out["mismatched_OTHER"] == 1 and out["mismatched_NEUTRAL_SITE"] == 1
    assert out["rows_from_another_artifact"] == 1 and out["games_without_a_served_row"] == 4
    assert [m["event_id"] for m in out["mismatches"]] == [b.event_id, c.event_id]


def test_served_rows_are_read_without_results_and_without_writing(tmp_path) -> None:
    ledger = _write_ledger(
        tmp_path / "ledger.db",
        [_row(COHORT[0], r85.CHAMPION, 0.6), _row(COHORT[1], r85.CHAMPION, 0.6, ledger_tier="main")],
    )
    before = ledger.read_bytes()
    rows = r85.served_rows(ledger)
    assert len(rows) == 1 and "result" not in rows[0] and "SENTINEL" not in rows[0].values()
    assert ledger.read_bytes() == before
    with pytest.raises(SystemExit, match="no ledger"):
        r85.served_rows(tmp_path / "absent.db")


@pytest.mark.parametrize(
    ("high", "log_delta", "expected"),
    [(-0.0001, -0.002, True), (0.0, -0.002, False), (0.0002, -0.002, False), (-0.0001, 0.001, False)],
)
def test_support_rule(high, log_delta, expected) -> None:
    assert r85.supports({"brier": {"ci95": [-0.01, high]}, "log_loss": {"delta": log_delta}}) is expected


def test_statistics_are_challenger_minus_champion() -> None:
    sample = [r85.Game(AS_OF, f"g{i}", f"2026-12-{1 + i // 2:02d}") for i in range(20)]
    results = {g.event_id: 1 for g in sample}
    replayed = {
        g.event_id: {"date": g.day, r85.CHAMPION: 0.6, r85.CHALLENGERS[0]: 0.7, r85.CHALLENGERS[1]: 0.5}
        for g in sample
    }
    out = r85.statistics(replayed, results, sample)["against_champion"]
    better, worse = (out[m] for m in r85.CHALLENGERS)
    assert better["brier"]["delta"] == pytest.approx(0.09 - 0.16)
    assert better["log_loss"]["delta"] == pytest.approx(math.log(0.6) - math.log(0.7))
    assert better["verdict"] == "FORWARD_SUPPORT" and worse["verdict"] == "NO_FORWARD_SUPPORT"


# ------------------------------------------------------------------ the default command


def test_status_gives_counts_and_parity_and_scores_nothing(world, monkeypatch, capsys) -> None:
    _forbid_scoring(monkeypatch)
    files = {p for p in world.rglob("*") if p.is_file() and ".git" not in p.parts}
    assert r85.main(["--data-root", str(world / "data"), "--ledger", str(world / "ledger.db")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["settled_games"] == len(COHORT) and out["both_triggers_met"] is True
    assert out["sample"] == {"games": 48, "last_date": "2026-12-10", "cut": "2026-12-10"}
    assert out["log_odds_test"]["read_date"] == "2026-12-11" and out["code_matches_canary"] is True
    for model_id in r85.MODELS:
        parity = out["served_parity"][model_id]
        assert parity["compared"] == parity["matched"] == len(COHORT)
    assert not out["missing_final_dates"] and not out["served_games_not_found"]
    assert files == {p for p in world.rglob("*") if p.is_file() and ".git" not in p.parts}

    # A different result on the last day changes nothing the default command prints.
    last = COHORT[-4:]
    flipped = [
        replace(g, home_score=g.away_score, away_score=g.home_score) if g in last else g for g in COHORT
    ]
    _write_data(world, WARMUP + flipped)
    r85.main(["--data-root", str(world / "data"), "--ledger", str(world / "ledger.db")])
    assert json.loads(capsys.readouterr().out) == out


def test_the_read_takes_no_chosen_paths(world) -> None:
    with pytest.raises(SystemExit, match="no path may be chosen"):
        r85.main(["read", "--data-root", str(world / "data")])
    _assert_nothing_spent(world)


# ------------------------------------------------------------------ the read: refusals


def test_refuses_with_neither_trigger_and_with_only_one(world, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    monkeypatch.setattr(r85, "MIN_GAMES", 400)  # the real trigger: 72 synthetic games are short of it
    (world / r85.NOTE_REL).write_text(r85.spec_hash(), encoding="utf-8")
    _run_git(world, "commit", "-q", "-am", "pin 400")
    _refused(world, "the rule needs 400")  # log-odds read taken, too few games
    _run_git(world, "rm", "-q", r85.A1_RESULT_REL)
    _run_git(world, "commit", "-q", "-m", "no log-odds read")
    _run_git(world, "checkout", "-q", "-b", "fresh", "HEAD")
    _refused(world, "held until the log-odds")  # neither
    monkeypatch.setattr(r85, "MIN_GAMES", SMALL_MIN)
    (world / r85.NOTE_REL).write_text(r85.spec_hash(), encoding="utf-8")
    _run_git(world, "commit", "-q", "-am", "pin small")
    _refused(world, "held until the log-odds")  # enough games, no log-odds read
    assert _status(world)["both_triggers_met"] is False


def test_an_uncommitted_log_odds_result_does_not_open_the_read(world) -> None:
    assert r85.a1_read(r85._git) == ("2026-12-11", "read and committed")
    (world / r85.A1_RESULT_REL).write_text(
        json.dumps({"status": "READ", "as_of": "2026-12-15T00:00:00+00:00"}), encoding="utf-8"
    )
    assert r85.a1_read(r85._git)[0] is None  # edited
    _refused(world, "uncommitted changes under the pinned paths")
    _run_git(world, "rm", "-q", "--cached", r85.A1_RESULT_REL)
    _run_git(world, "commit", "-q", "-m", "untrack")
    assert r85.a1_read(r85._git)[0] is None  # never committed in this state
    _refused(world, "uncommitted changes under the pinned paths")


def test_a_log_odds_result_without_a_read_keeps_the_rule_held(world) -> None:
    (world / r85.A1_RESULT_REL).write_text(json.dumps({"status": "COLLECTING"}), encoding="utf-8")
    _run_git(world, "commit", "-q", "-am", "not a read")
    _refused(world, "held until the log-odds.*does not record a read")


def test_refuses_too_few_games(world, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    _write_data(world, WARMUP + COHORT[: SMALL_MIN - 1])
    _refused(world, "39 games after 2026-11-28 have settled")


def test_waits_for_the_date_of_the_last_game_to_end(world, monkeypatch) -> None:
    _write_data(world, WARMUP + COHORT[:SMALL_MIN])
    monkeypatch.setattr(r85, "utc_now", lambda: datetime(2026, 12, 9, 3, tzinfo=UTC))  # still 12-08 ET
    (world / r85.A1_RESULT_REL).write_text(
        json.dumps({"status": "READ", "as_of": "2026-12-02T15:00:00+00:00"}), encoding="utf-8"
    )
    _run_git(world, "commit", "-q", "-am", "early log-odds read")
    _refused(world, "not over yet")


@pytest.mark.parametrize(
    "path",
    [
        r85.SCRIPT_REL,
        r85.NOTE_REL,
        r85.STUDY_SPEC_REL,
        r85.STUDY_DOC_REL,
        "src/model_prediction/placeholder.py",
        f"config/models/{r85.CHAMPION}.json",
    ],
)
def test_refuses_an_uncommitted_scorer_or_spec(world, monkeypatch, path) -> None:
    _forbid_scoring(monkeypatch)
    with (world / path).open("a", encoding="utf-8") as handle:
        handle.write("\n")
    _refused(world, "uncommitted changes under the pinned paths")


@pytest.mark.parametrize("path", [r85.SCRIPT_REL, r85.NOTE_REL])
def test_refuses_a_scorer_or_note_that_was_never_committed(world, path) -> None:
    _run_git(world, "rm", "-q", "--cached", path)
    _run_git(world, "commit", "-q", "-m", "drop")
    _refused(world, "must be committed")


def test_refuses_changed_constants_and_a_changed_study_spec(world, monkeypatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(r85, "MIN_GAMES", SMALL_MIN + 1)
        _refused(world, "no longer match SCORER_NOTE")
    with (world / r85.STUDY_SPEC_REL).open("a", encoding="utf-8") as handle:
        handle.write(" ")
    _run_git(world, "commit", "-q", "-am", "edited spec")
    _refused(world, "no longer matches its pinned sha256")


def test_refuses_when_git_cannot_answer(world) -> None:
    for failing in ("log", "ls-files", "status", "rev-parse"):

        def git(args, failing=failing):
            return None if args[0] == failing else r85._git(args)

        with pytest.raises(SystemExit, match="REFUSED"):
            r85.read(world / "data", world / "ledger.db", git)
        _assert_nothing_spent(world)


@pytest.mark.parametrize("rel", [r85.READ_LOG_REL, r85.RESULT_REL])
def test_refuses_a_second_read_even_when_it_lives_on_another_branch(world, monkeypatch, rel) -> None:
    _forbid_scoring(monkeypatch)
    _run_git(world, "checkout", "-q", "-b", "elsewhere")
    (world / rel).parent.mkdir(parents=True, exist_ok=True)
    (world / rel).write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="already taken"):
        _read(world)
    _run_git(world, "add", rel)
    _run_git(world, "commit", "-q", "-m", "read")
    _run_git(world, "checkout", "-q", "main")
    assert not (world / rel).exists()
    with pytest.raises(SystemExit, match="already committed on some branch"):
        _read(world)
    _assert_nothing_spent(world)


@pytest.mark.parametrize(
    ("break_it", "match"),
    [
        ("final", "missing_final_dates.*2026-12-03"),
        ("scoreboard", "missing_scoreboard_dates.*2026-12-04"),
        ("served", "served_games_not_found.*c0021"),
        ("history", "games are missing from the history"),
    ],
)
def test_refuses_missing_games_or_finals(world, monkeypatch, break_it, match) -> None:
    _forbid_scoring(monkeypatch)
    games = WARMUP + COHORT
    victim = next(g for g in COHORT if r85.fwd._day(g.start) == "2026-12-03")
    if break_it == "final":
        _write_data(world, [g for g in games if g != victim], listed=games)
    elif break_it == "scoreboard":
        (world / "data/raw/nba/2026-12-04/scores_nba.json").unlink()
    elif break_it == "served":
        # gone from the store and from the scoreboards: only the ledger still knows the game
        gone = [g for g in games if g.event_id != "c0021"]
        _write_data(world, gone)
    else:
        _write_data(world, games[1:])
    _refused(world, match)


def test_refuses_drifted_code_and_an_impossible_cross_check(world, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setitem(r85.CANARY_BAND_INPUT, "elo_probability", 0.96)
        _refused(world, "canary")
    _write_ledger(world / "ledger.db", [r for r in _served(WARMUP + COHORT) if r["model_id"] == r85.CHAMPION])
    _refused(world, "no served Flat row to cross-check against for: nba-elo-logit-v11")


# ------------------------------------------------------------------ the read


def test_reads_once_and_writes_the_log_and_result(world) -> None:
    out = _read(world)
    assert out["sample_games"] == 48 and out["sample_last_date"] == "2026-12-10"
    assert out["sample_first_date"] == "2026-11-29"
    assert set(out["statistics"]["against_champion"]) == set(r85.CHALLENGERS)
    assert out["statistics"]["models"][r85.CHAMPION]["n"] == 48
    assert out["history_reproduces_study_holdout"] is False  # synthetic history
    assert json.loads((world / r85.RESULT_REL).read_text(encoding="utf-8")) == json.loads(json.dumps(out))
    log = (world / r85.READ_LOG_REL).read_text(encoding="utf-8").splitlines()
    assert len(log) == 1 and json.loads(log[0])["spec_hash"] == r85.spec_hash()
    with pytest.raises(SystemExit, match="already taken"):
        _read(world)


def test_the_log_exists_before_any_later_figure_and_a_crash_spends_the_read(world, monkeypatch) -> None:
    real = r85.outcomes

    def crash(games, sample):
        if sample[-1].day <= r85.STUDY_LAST_DAY:  # the rehearsal
            return real(games, sample)
        assert (world / r85.READ_LOG_REL).exists() and _marker(world).exists()
        raise RuntimeError("crash while scoring")

    monkeypatch.setattr(r85, "outcomes", crash)
    with pytest.raises(RuntimeError):
        _read(world)
    assert (world / r85.READ_LOG_REL).exists() and not (world / r85.RESULT_REL).exists()
    with pytest.raises(SystemExit, match="already taken"):
        _read(world)


# ------------------------------------------------------------------ rehearsal and writing


def test_only_study_games_are_scored_before_the_read_log(world, monkeypatch) -> None:
    real = r85.statistics
    calls = []

    def spy(replayed, results, sample):
        calls.append(
            ((world / r85.READ_LOG_REL).exists(), min(g.day for g in sample), max(g.day for g in sample))
        )
        assert set(results) == {g.event_id for g in sample}
        return real(replayed, results, sample)

    monkeypatch.setattr(r85, "statistics", spy)
    _read(world)
    (before, _, rehearsed_to), (after, read_from, _) = calls
    assert before is False and rehearsed_to == r85.STUDY_LAST_DAY
    assert after is True and read_from == r85.FIRST_DAY


@pytest.mark.parametrize("failure", ["statistics", "serialisation"])
def test_a_failing_rehearsal_costs_nothing(world, monkeypatch, failure) -> None:
    real = r85.statistics

    def broken(*args):
        if failure == "statistics":
            raise MemoryError("low memory")
        return {**real(*args), "unwritable": object()}

    monkeypatch.setattr(r85, "statistics", broken)
    with pytest.raises(MemoryError if failure == "statistics" else TypeError):
        _read(world)
    _assert_nothing_spent(world)


def test_an_unwritable_result_directory_costs_nothing(world, monkeypatch) -> None:
    def full(path, _text):
        path.with_suffix(".tmp").write_text("partial", encoding="utf-8")
        raise OSError("no space left")

    monkeypatch.setattr(r85.fwd, "_write_once", full)
    _refused(world, "cannot be written beside")
    assert not list((world / r85.RESULT_REL).parent.glob("*.tmp"))


def test_a_result_that_cannot_be_written_after_the_read_is_printed(world, monkeypatch, capsys) -> None:
    real = r85.fwd._write_once

    def fails_for_the_result(path, text):
        if path.name == "result.json":
            raise OSError("no space left")
        real(path, text)

    monkeypatch.setattr(r85.fwd, "_write_once", fails_for_the_result)
    with pytest.raises(SystemExit, match="THE READ IS SPENT"):
        _read(world)
    printed = json.loads(capsys.readouterr().out)
    assert printed["sample_games"] == 48 and set(printed["statistics"]["against_champion"]) == set(
        r85.CHALLENGERS
    )
    assert (world / r85.READ_LOG_REL).exists() and _marker(world).exists()
    assert not (world / r85.RESULT_REL).exists()


# ------------------------------------------------------------------ the shared marker


def test_the_marker_refuses_a_second_read_from_another_checkout(world, monkeypatch, tmp_path_factory) -> None:
    other = tmp_path_factory.mktemp("other") / "checkout"
    _run_git(world, "worktree", "add", "-q", "-b", "other", str(other))
    _read(world)
    assert json.loads(_marker(world).read_text(encoding="utf-8"))["spec_hash"] == r85.spec_hash()
    monkeypatch.setattr(r85, "REPO", other)
    assert r85.marker_path(r85._git) == _marker(world).resolve()
    assert not (other / r85.READ_LOG_REL).exists()  # the first read is not committed anywhere
    with pytest.raises(SystemExit, match="already taken from some checkout"):
        r85.read(world / "data", world / "ledger.db")
    assert not (other / r85.READ_LOG_REL).exists()


def test_a_marker_alone_refuses_and_shows_as_read(world, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    _marker(world).write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="shared marker"):
        _read(world)
    assert not (world / r85.READ_LOG_REL).exists()
    assert _status(world)["read_taken"] is True


def test_the_marker_is_exclusive_when_two_reads_race(world, monkeypatch) -> None:
    real = r85.rehearse

    def overtaken(*args):
        out = real(*args)
        _marker(world).write_text("theirs", encoding="utf-8")  # taken after this read passed its guard
        return out

    monkeypatch.setattr(r85, "rehearse", overtaken)
    with pytest.raises(SystemExit, match="just taken"):
        _read(world)
    assert _marker(world).read_text(encoding="utf-8") == "theirs"
    assert not (world / r85.READ_LOG_REL).exists() and not (world / r85.RESULT_REL).exists()


def test_a_read_log_that_cannot_be_created_releases_the_marker(world, monkeypatch) -> None:
    monkeypatch.setattr(r85, "READ_LOG_REL", "src/model_prediction/placeholder.py/read_log.jsonl")
    with pytest.raises(OSError):
        _read(world)
    assert not _marker(world).exists() and not (world / r85.RESULT_REL).exists()


def test_refuses_when_git_cannot_name_the_common_directory(world) -> None:
    def git(args):
        return None if "--git-common-dir" in args else r85._git(args)

    with pytest.raises(SystemExit, match="common directory"):
        r85.read(world / "data", world / "ledger.db", git)
    _assert_nothing_spent(world)


# ------------------------------------------------------------------ unexplained parity mismatches


def _shift_served(world: Path, event_ids: Sequence[str]) -> None:
    """Served champion rows of these games no longer match the replay."""
    rows = _served(WARMUP + COHORT)
    for row in rows:
        if row["event_id"] in event_ids and row["model_id"] == r85.CHAMPION:
            row["model_probability"] = round(row["model_probability"] - 0.003, 6)
    _write_ledger(world / "ledger.db", rows)


def test_an_unexplained_mismatch_refuses_before_anything_is_spent(world, monkeypatch) -> None:
    _forbid_scoring(monkeypatch)
    _shift_served(world, [COHORT[5].event_id])
    _refused(world, "1 served rows differ from the replay outside neutral-site games.*c0005")
    assert _status(world)["unexplained_parity_mismatches"] == 1


def test_a_neutral_site_mismatch_does_not_block(world) -> None:
    _shift_served(world, [COHORT[5].event_id])
    _write_data(world, WARMUP + COHORT, neutral=[COHORT[5].event_id])
    out = _read(world)
    assert out["served_parity"][r85.CHAMPION]["mismatched_NEUTRAL_SITE"] == 1
    assert out["accepted_parity_mismatches"] == [] and out["accept_parity_mismatches"] is False


def test_a_mismatch_after_the_sample_does_not_block(world) -> None:
    _shift_served(world, [COHORT[-1].event_id])
    assert _read(world)["accepted_parity_mismatches"] == []


def test_the_accept_flag_reads_and_records_every_mismatch(world, capsys) -> None:
    shifted = [g.event_id for g in COHORT[:45]]
    _shift_served(world, shifted)
    with pytest.raises(SystemExit, match="45 served rows differ"):
        r85.main(["read"])
    _assert_nothing_spent(world)
    with pytest.raises(SystemExit, match="belongs to the read"):
        r85.main(["--accept-parity-mismatches"])
    assert r85.main(["read", "--accept-parity-mismatches"]) == 0
    log = json.loads((world / r85.READ_LOG_REL).read_text(encoding="utf-8"))
    result = json.loads((world / r85.RESULT_REL).read_text(encoding="utf-8"))
    for record in (log, result):
        assert record["accept_parity_mismatches"] is True
        assert sorted(m["event_id"] for m in record["accepted_parity_mismatches"]) == shifted
        assert {m["model_id"] for m in record["accepted_parity_mismatches"]} == {r85.CHAMPION}


# ------------------------------------------------------------------ Eastern dates


def test_dates_are_eastern_when_the_utc_date_is_a_day_later(world) -> None:
    late = [replace(g, event_start_utc=(g.start + timedelta(hours=3)).isoformat()) for g in COHORT]
    assert (
        late[0].event_start_utc.startswith("2026-11-30T02") and r85.fwd._day(late[0].start) == r85.FIRST_DAY
    )
    _write_data(world, WARMUP + late)
    rows = _served(WARMUP + late)
    for row in rows:  # the ledger stores tips with the Eastern offset
        start = datetime.fromisoformat(row["event_start_utc"]).astimezone(r85.fwd.EASTERN)
        row["event_start_utc"] = start.strftime("%Y-%m-%dT%H:%M:%S%z")
    _write_ledger(world / "ledger.db", rows)
    # 03:00 UTC on 12-11 is still 12-10 in Eastern time, so the sample stops on 12-09.
    (world / r85.A1_RESULT_REL).write_text(
        json.dumps({"status": "READ", "as_of": "2026-12-11T03:00:00+00:00"}), encoding="utf-8"
    )
    _run_git(world, "commit", "-q", "-am", "late read")
    out = _read(world)
    assert (out["sample_first_date"], out["sample_last_date"], out["sample_games"]) == (
        "2026-11-29",
        "2026-12-09",
        44,
    )
    assert out["served_parity"][r85.CHAMPION]["matched"] == 44
