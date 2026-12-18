"""The calibration audit on synthetic ledgers (scripts/calibration_tournament_audit.py)."""

from __future__ import annotations

import importlib.util
import json
import random
import sqlite3
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "calibration_tournament_audit",
    Path(__file__).resolve().parents[1] / "scripts" / "calibration_tournament_audit.py",
)
audit_script = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit_script
_SPEC.loader.exec_module(audit_script)

MODEL = "ncaab-total-v6"
COLUMNS = (
    "pick_id",
    "ledger_tier",
    "sport",
    "model_id",
    "event_id",
    "created_at_utc",
    "event_start_utc",
    "market_type",
    "status",
    "result",
    "decision_payload_json",
)
START = datetime(2026, 11, 1, 23, 0, tzinfo=UTC)


def _row(
    index: int, day: int, probability: float, won: bool, served: float | None = None, **changes: object
) -> dict:
    start = START + timedelta(days=day)
    row = {
        "pick_id": f"p{index}",
        "ledger_tier": "flat",
        "sport": "ncaab",
        "model_id": MODEL,
        "event_id": f"e{index}",
        "created_at_utc": (start - timedelta(hours=3)).isoformat(),
        "event_start_utc": start.isoformat(),
        "market_type": "total",
        "status": "settled",
        "result": "win" if won else "loss",
    }
    row.update(changes)
    row["decision_payload_json"] = json.dumps(
        {
            "league": str(row["sport"]).upper(),
            "model_version": row["model_id"],
            "market_type": row["market_type"],
            "model_probability": str(probability if served is None else served),
            "model_probability_raw": str(probability),
        }
    )
    return row


def _database(path: Path, rows: list[dict]) -> Path:
    conn = sqlite3.connect(path)
    conn.execute(f"CREATE TABLE ledger_records ({', '.join(COLUMNS)})")
    conn.executemany(
        f"INSERT INTO ledger_records VALUES ({', '.join('?' * len(COLUMNS))})",
        [tuple(row[column] for column in COLUMNS) for row in rows],
    )
    conn.commit()
    conn.close()
    return path


def _read(database: Path, tier: str, models: tuple[str, ...] = (MODEL,)) -> list[dict]:
    conn = sqlite3.connect(database)
    conn.row_factory = sqlite3.Row
    try:
        return audit_script.ledger_rows(conn, tier, "ncaab", models)
    finally:
        conn.close()


def _slate(rate, *, days: int = 40, per_day: int = 10, seed: int = 3, **changes: object) -> list[dict]:
    """Stated probabilities of 20% to 80%; each side wins with probability ``rate(stated)``."""
    rng = random.Random(seed)
    rows = []
    for index in range(days * per_day):
        stated = rng.uniform(0.2, 0.8)
        rows.append(_row(index, index // per_day, round(stated, 4), rng.random() < rate(stated), **changes))
    return rows


def _only(tmp_path: Path, rows: list[dict], market: str = "total", model: str = MODEL) -> dict:
    database = _database(tmp_path / "ledgers.db", rows)
    (result,) = audit_script.audit(database, {("ncaab", market): model}, None)
    return result


def _spy(monkeypatch) -> list[list[float]]:
    """Replace the fitters with one that records what it was trained on."""
    trained: list[list[float]] = []

    class Spy:
        @classmethod
        def fit(cls, probabilities, _outcomes, _model):
            trained.append(probabilities)
            return cls()

        def transform(self, probability):
            return probability

    monkeypatch.setattr(audit_script, "FITTERS", {"spy": Spy})
    monkeypatch.setattr(audit_script, "METHODS", ("identity", "spy"))
    return trained


def test_a_probability_with_no_information_is_shrunk_by_the_tested_rules(tmp_path):
    result = _only(tmp_path, _slate(lambda stated: 0.5, seed=1))

    # The slope check rejects the flat curve a correct calibrator draws here, so identity is served.
    assert result["current"].method == "identity"
    assert result["fallback"].method != "identity"
    assert result["oof"].method != "identity"
    assert result["paired"].method != "identity"
    assert result["paired"].served == "served"
    assert result["paired"].brier < result["paired"].raw_brier - 0.01
    assert result["oof"].against_identity.endswith("days") and " -0." in result["oof"].against_identity


def test_a_calibrated_probability_stays_identity_under_the_paired_rule(tmp_path):
    result = _only(tmp_path, _slate(lambda stated: stated))

    assert result["paired"].method == "identity"
    assert result["paired"].served == "identity_champion"


def test_the_current_rule_reads_an_undefined_slope_as_perfect(tmp_path, monkeypatch):
    # Seed 3: the isotonic fit's own calibration regression is singular, so it passes the slope check
    # that every other method, identity included, fails. Its OOF log loss is worse than identity's, so
    # the tournament no longer crowns it; the pick is forced here to keep the report's note covered.
    rows = _slate(lambda stated: 0.5, seed=3)
    real_dir, forced_dir = tmp_path / "real", tmp_path / "forced"
    real_dir.mkdir()
    forced_dir.mkdir()
    assert _only(real_dir, rows)["current"].method == "identity"

    real = audit_script.pipeline.evaluate_calibration_for_group

    def crown_isotonic(*args, **kwargs):
        return replace(real(*args, **kwargs), champion_calibrator_method="isotonic")

    monkeypatch.setattr(audit_script.pipeline, "evaluate_calibration_for_group", crown_isotonic)
    result = _only(forced_dir, rows)

    assert result["current"].method == "isotonic"
    assert "slope undefined" in result["current"].note
    assert "isotonic (slope undefined, read as 1)" in audit_script.render([result])


def test_too_few_game_days_admit_nothing(tmp_path):
    result = _only(tmp_path, _slate(lambda stated: 0.5, days=12, per_day=40))

    assert result["oof"].method != "identity"
    assert result["paired"].method == "identity"


def test_days_before_a_method_could_be_fitted_do_not_count_for_it(tmp_path, monkeypatch):
    # 150 games over 30 days: temperature needs 100, so only the last 50 rows (10 days) are fitted.
    monkeypatch.setattr(audit_script, "FITTERS", {"temperature": audit_script.TemperatureCalibrator})
    monkeypatch.setattr(audit_script, "METHODS", ("identity", "temperature"))

    result = _only(tmp_path, _slate(lambda stated: 0.5, days=30, per_day=5, seed=1))

    assert result["held"][1] >= audit_script.MIN_PAIRED_DAYS
    assert (result["oof"].method, result["oof"].rows, result["oof"].days) == ("temperature", 50, 10)
    assert result["oof"].against_identity.endswith("50 rows over 10 days")
    assert result["paired"].method == "identity"

    # Only the day floor holds it back: the same rows pass once ten fitted days are enough.
    monkeypatch.setattr(audit_script, "MIN_PAIRED_DAYS", 10)
    (again,) = audit_script.audit(tmp_path / "ledgers.db", {("ncaab", "total"): MODEL}, None)
    assert again["paired"].method == "temperature"


def test_methods_are_ranked_on_the_rows_they_share(monkeypatch):
    # "early" is fitted everywhere and is far the best on the last rows; "late" only exists there, so
    # its mean over its own rows beats "early"'s mean over everything.
    class Early:
        @classmethod
        def fit(cls, _probabilities, _outcomes, _model):
            return cls()

        def transform(self, probability):
            return 0.9 if probability == 0.6 else 0.5001

    class Late:
        @classmethod
        def fit(cls, probabilities, _outcomes, model):
            return cls() if len(probabilities) >= 140 else audit_script.IdentityCalibrator(model)

        def transform(self, probability):
            return 0.75 if probability == 0.6 else probability

    monkeypatch.setattr(audit_script, "FITTERS", {"early": Early, "late": Late})
    monkeypatch.setattr(audit_script, "METHODS", ("identity", "early", "late"))
    samples = [
        audit_script.Sample(f"2026-11-{1 + i // 10:02d}", 0.6 if i >= 140 else 0.5, 1) for i in range(200)
    ]

    oof, _paired, _held = audit_script.pooled_choices("ncaab", "total", MODEL, samples)

    assert oof.method == "early"


def test_a_group_no_method_can_fit_says_so(tmp_path):
    result = _only(tmp_path, _slate(lambda stated: 0.5, days=8, per_day=5))

    assert result["oof"].note == "no method had enough rows to fit"
    assert "identity (no method had enough rows to fit)" in audit_script.render([result])


def test_a_market_anchor_is_never_recalibrated(tmp_path):
    rows = _slate(lambda stated: 0.5, seed=1, model_id="nba-anchor-v10", sport="nba")
    database = _database(tmp_path / "ledgers.db", rows)

    (result,) = audit_script.audit(database, {("nba", "total"): "nba-anchor-v10"}, None)

    assert result["fallback"].method != "identity"  # the evidence would move it under the other rules
    assert (result["oof"].method, result["paired"].method) == ("identity", "identity")
    assert "market anchor" in result["paired"].note


def test_one_game_counts_once_with_its_last_decision_before_the_start(tmp_path):
    rows = _slate(lambda stated: stated)
    start = datetime.fromisoformat(rows[0]["event_start_utc"])
    earlier = (start - timedelta(hours=1)).isoformat()
    later = _row(9001, 0, 0.9, True, event_id="e0", ledger_tier="main", created_at_utc=earlier)
    after = _row(9002, 0, 0.1, True, event_id="e0", created_at_utc=(start + timedelta(hours=1)).isoformat())
    database = _database(tmp_path / "ledgers.db", [*rows, later, after])

    both = [*_read(database, "main"), *_read(database, "flat")]
    samples = audit_script.one_per_game(both, "ncaab", "total", MODEL)

    assert len(samples) == len(rows)
    assert [s.probability for s in samples if s.day == "2026-11-01"].count(0.9) == 1
    assert 0.1 not in [s.probability for s in samples]


def test_a_push_as_the_last_decision_leaves_the_game_out(tmp_path):
    rows = _slate(lambda stated: stated)
    start = datetime.fromisoformat(rows[0]["event_start_utc"])
    later = (start - timedelta(hours=1)).isoformat()
    push = _row(9003, 0, 0.7, True, event_id="e0", result="push", created_at_utc=later)

    result = _only(tmp_path, [*rows, push])

    assert result["paired"].sample == len(rows) - 1


def test_ncaab_rows_are_scored_on_the_raw_probability(tmp_path):
    database = _database(tmp_path / "ledgers.db", [_row(1, 0, 0.31, True, served=0.64)])

    (sample,) = audit_script.one_per_game(_read(database, "flat"), "ncaab", "total", MODEL)

    assert sample.probability == 0.31
    assert sample.known == START + audit_script.GAME_LENGTH


def test_every_held_out_row_is_predicted_from_earlier_days_only(monkeypatch):
    samples = [audit_script.Sample(f"2026-11-{1 + i // 10:02d}", 0.6, i % 2) for i in range(200)]
    trained = _spy(monkeypatch)

    held, predictions, fitted = audit_script.out_of_fold(samples, MODEL)

    slices = audit_script.folds(samples)
    assert slices[0][0] > 0 and slices[-1][1] == len(samples)
    assert held == samples[slices[0][0] :]
    assert len(predictions["spy"]) == len(fitted["spy"]) == len(held) < len(samples)
    assert [len(seen) for seen in trained] == [start for start, _ in slices]
    assert all(samples[start].day > samples[start - 1].day for start, _ in slices)


def test_a_fold_never_learns_from_a_game_unfinished_at_its_first_decision(monkeypatch):
    samples = []
    for i in range(200):
        start = START + timedelta(days=i // 10)
        # Every game is priced two days ahead, so the two preceding days are still unplayed.
        samples.append(
            audit_script.Sample(
                start.date().isoformat(), 0.6, i % 2, start - timedelta(days=2), start + timedelta(hours=4)
            )
        )
    trained = _spy(monkeypatch)

    audit_script.out_of_fold(samples, MODEL)

    for (start, _end), seen in zip(audit_script.folds(samples), trained, strict=True):
        assert len(seen) == sum(s.known <= samples[start].decided for s in samples) < start


def test_the_v7_engine_rows_logged_as_v6_count_for_v7(tmp_path):
    rows = _slate(lambda stated: 0.5, model_id="ncaab-spread-v6", market_type="spread")
    for row in rows:
        payload = json.loads(row["decision_payload_json"])
        payload["model_input_snapshot_json"] = json.dumps({"features": {"margin_engine": "v7"}})
        row["decision_payload_json"] = json.dumps(payload)

    result = _only(tmp_path, rows, market="spread", model="ncaab-spread-v7")

    assert result["paired"].sample == len(rows)


def test_the_current_choice_is_what_the_pipeline_would_publish(tmp_path):
    # The Main group is the larger one here, so the writer publishes it rather than Flat.
    main = _slate(lambda stated: 0.5, days=30, per_day=6, seed=1, ledger_tier="main")
    flat = _slate(lambda stated: stated, days=30, per_day=4, seed=2)
    for row in flat:
        row["pick_id"] = "f" + row["pick_id"]
    database = _database(tmp_path / "ledgers.db", [*main, *flat])
    calibration = tmp_path / "data" / "calibration"
    with audit_script._pipeline_reads(_read(database, "main"), _read(database, "flat")):
        audit_script.pipeline.run_full_calibration_pipeline(
            data_root=tmp_path / "data", output_dir=tmp_path / "out", update_artifacts=True
        )
    artifact = calibration / "models" / f"{MODEL}.total_calibrator.json"
    published = json.loads(artifact.read_text("utf-8"))

    (result,) = audit_script.audit(database, {("ncaab", "total"): MODEL}, calibration)
    current = result["current"]

    assert (current.tier, current.sample) == ("main", 180)
    assert published["sample_size"] == current.sample
    assert published["champion_method"] == current.method
    assert published["baseline_brier"] == current.raw_brier
    assert published["calibrated_oof_brier"] == current.brier
    assert result["on_file"].startswith(f"{current.method}: ")


def test_nothing_is_written(tmp_path, monkeypatch):
    database = _database(tmp_path / "ledgers.db", _slate(lambda stated: 0.5))
    before = database.read_bytes()
    original = audit_script.pipeline.MultiSportPickLedger

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the audit wrote a file")

    with monkeypatch.context() as patched:
        for name in ("write_text", "write_bytes", "mkdir"):
            patched.setattr(Path, name, refuse)
        audit_script.audit(database, {("ncaab", "total"): MODEL}, tmp_path)

    assert database.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ledgers.db"]
    assert audit_script.pipeline.MultiSportPickLedger is original


def test_the_report_names_every_champion(tmp_path):
    database = _database(tmp_path / "ledgers.db", _slate(lambda stated: 0.5))

    results = audit_script.audit(
        database, {("ncaab", "total"): MODEL, ("nfl", "total"): "nfl-total-structural-v7.1"}, None
    )
    report = audit_script.render(results)

    assert "ncaab-total-v6" in report and "nfl-total-structural-v7.1" in report
    assert "too few rows" in report and "identity (too few games or game days)" in report


@pytest.mark.parametrize("count", [0, 5, 19])
def test_a_group_below_the_floor_is_left_alone(tmp_path, count):
    result = _only(tmp_path, _slate(lambda stated: 0.5, days=40)[:count])

    assert result["current"] is None
    assert result["paired"].method == "identity"
