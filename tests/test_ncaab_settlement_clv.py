"""Settlement fills closing_* / probability_clv for NCAAB from the runtime-root snapshot archive.

Settlement derives its data root from the ledger path (the checkout's legacy ``data/``) while
Polymarket snapshots live under the runtime root since 2026-11-04, so the closing lookup always
missed and no NCAAB row ever carried a closing quote or CLV (quick task 261115-1m3).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from model_prediction.cli import settle as settle_module
from model_prediction.config import PROJECT_ROOT
from model_prediction.domain import League, MarketType, ModelOrigin, PickRequest
from model_prediction.eligibility import EligibilityResult
from model_prediction.entities import CanonicalTeam
from model_prediction.ledger import PickLedger

SLUG = "tsc-cbb-aaaa-bbbb-2026-11-14-145pt5"
CLOSING_FIELDS = (
    "closing_line",
    "closing_american_odds",
    "closing_implied_probability",
    "closing_raw_implied_probability",
    "probability_clv",
)


def _settle_fixture(
    tmp_path,
    monkeypatch,
    *,
    archive: bool,
    at_decision: str | None = None,
    models: tuple[str, ...] = ("ncaab-total-v6",),
):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("MODEL_PREDICTION_RUNTIME_ROOT", str(runtime))
    start = datetime.now(UTC) - timedelta(hours=3)
    if archive:
        folder = runtime / "odds" / "ncaab" / start.date().isoformat()
        folder.mkdir(parents=True)
        snapshots = [
            # Earlier quote, then the last pre-tip quote that must win, then a post-tip quote
            # that may never be used as the close.
            (start - timedelta(hours=2), 0.48, 0.54),
            (start - timedelta(minutes=2), 0.52, 0.50),
            (start + timedelta(minutes=30), 0.99, 0.02),
        ]
        # The row's own decision quote, observed exactly at decision time (start-5h): never a
        # close. "only" leaves it as the sole quote; "extra" adds it to the others.
        if at_decision == "only":
            snapshots = [(start - timedelta(hours=5), 0.47, 0.55)]
        elif at_decision == "extra":
            snapshots.append((start - timedelta(hours=5), 0.47, 0.55))
        folder.joinpath("polymarket_snapshots.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "event_id": "g1",
                        "market_slug": SLUG,
                        "market_type": "total",
                        "line": 145.5,
                        "observed_at_utc": observed.isoformat(),
                        "long": {"description": "Over", "ask": over_ask},
                        "short": {"description": "Under", "ask": under_ask},
                    }
                )
                + "\n"
                for observed, over_ask, under_ask in snapshots
            ),
            encoding="utf-8",
        )
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    requests = {
        model: PickRequest(
            event_start_utc=start.isoformat(),
            event_id="g1",
            league=League.NCAAB,
            away_team="Aaaa",
            home_team="Bbbb",
            market_type=MarketType.TOTAL,
            selection="over",
            line=145.5,
            sportsbook="polymarket_us_indicative",
            american_odds=-110,
            model_probability=0.6,
            model_uncertainty=0.05,
            model_version=model,
            rationale=f"fixture market_slug={SLUG}",
            risks="",
            model_origin=ModelOrigin.STATISTICAL_MODEL,
            model_enabled=True,
        )
        for model in models
    }
    away = CanonicalTeam("Aaaa", League.NCAAB, "Aaaa", "AAA", True, None, None, ())
    home = CanonicalTeam("Bbbb", League.NCAAB, "Bbbb", "BBB", True, None, None, ())
    rows = [
        ledger.append_evaluated(
            item,
            EligibilityResult(False, "CALL", "PAPER_CALL_MODEL_UNVALIDATED", 1.0, 60, 0.05, 0.05, away, home),
            now=start - timedelta(hours=5),
        )
        for item in requests.values()
    ]
    row = rows[0]
    monkeypatch.setattr(
        settle_module,
        "_find_espn_result",
        lambda *a, **k: {
            "status_name": "STATUS_FINAL",
            "completed": True,
            "away_score": 70,
            "home_score": 80,
        },
    )
    config = {
        "project": {
            # The legacy repo data/ root, exactly what scheduled settlement computes.
            "ledger_path": str(PROJECT_ROOT / "data" / "picks.xlsx"),
            "market_odds_snapshot_path": str(tmp_path / "no_market_odds.jsonl"),
        }
    }
    outcome = settle_module._settle_all_unsettled(
        SimpleNamespace(), config, ledger, espn=SimpleNamespace(), scoreboard_cache={}
    )
    assert [item["pick_id"] for item in outcome["settled"]] == [item["pick_id"] for item in rows], outcome
    return ledger, row["pick_id"], config


def _row(ledger, pick_id):
    return next(item for item in ledger.rows() if item["pick_id"] == pick_id)


def test_settlement_captures_the_last_pre_tip_quote_as_the_close(tmp_path, monkeypatch):
    ledger, pick_id, config = _settle_fixture(tmp_path, monkeypatch, archive=True)
    row = _row(ledger, pick_id)
    assert row["status"] == "settled"
    assert float(row["closing_implied_probability"]) == 0.52  # the over ask at the last pre-tip quote
    assert float(row["closing_raw_implied_probability"]) == 0.52
    assert row["probability_clv"] != ""

    # Idempotent: a second pass skips the settled row and leaves every closing field intact.
    before = {field: row[field] for field in CLOSING_FIELDS}
    settle_module._settle_all_unsettled(
        SimpleNamespace(), config, ledger, espn=SimpleNamespace(), scoreboard_cache={}
    )
    again = _row(ledger, pick_id)
    assert {field: again[field] for field in CLOSING_FIELDS} == before


def test_settlement_without_an_archived_quote_leaves_empty_strings_not_none(tmp_path, monkeypatch):
    ledger, pick_id, _ = _settle_fixture(tmp_path, monkeypatch, archive=False)
    row = _row(ledger, pick_id)
    assert row["status"] == "settled"
    for field in CLOSING_FIELDS:
        assert row[field] == "", field


def test_snapshot_at_decision_time_is_never_the_close(tmp_path, monkeypatch):
    ledger, pick_id, _ = _settle_fixture(tmp_path, monkeypatch, archive=True, at_decision="extra")
    row = _row(ledger, pick_id)
    assert row["status"] == "settled"
    # The start-2min quote still wins; the decision-time quote (0.47) is excluded.
    assert float(row["closing_implied_probability"]) == 0.52


def test_only_the_decision_quote_leaves_empty_strings_not_a_fake_zero_clv(tmp_path, monkeypatch):
    # Before 261120-nip the decision's own quote was the last pre-tip snapshot and became the
    # close, so every NCAAB row recorded a fake 0 CLV (339 of 339 settled rows, 2026-11-20).
    ledger, pick_id, _ = _settle_fixture(tmp_path, monkeypatch, archive=True, at_decision="only")
    row = _row(ledger, pick_id)
    assert row["status"] == "settled"
    for field in CLOSING_FIELDS:
        assert row[field] == "", field


def test_one_settle_pass_reads_a_slates_snapshot_file_once_for_all_its_picks(tmp_path, monkeypatch):
    """Every pick used to rescan the whole file: 1,046 s for one NCAAB night (2026-12-23)."""
    modes = []
    real_open = Path.open

    def counting_open(self, mode="r", *args, **kwargs):
        if self.name == "polymarket_snapshots.jsonl" and "w" not in mode:
            modes.append(mode)
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)
    models = ("ncaab-total-v6", "ncaab-total-v7", "ncaab-total-v8")
    ledger, _, _ = _settle_fixture(tmp_path, monkeypatch, archive=True, models=models)

    assert [float(row["closing_implied_probability"]) for row in ledger.rows()] == [0.52] * 3
    # One pass to index the file, then one short read per pick, and no text-mode scan.
    assert modes == ["rb"] * (1 + len(models))


def test_run_settle_shares_the_snapshot_stores_across_all_its_ledgers(tmp_path, monkeypatch):
    """Main, flat, research and gated ledgers hold the same slates: one index per file for the run."""
    folder = tmp_path / "odds" / "ncaab" / "2026-11-14"
    folder.mkdir(parents=True)
    quote = {
        "market_slug": SLUG,
        "market_type": "total",
        "line": 145.5,
        "observed_at_utc": "2026-11-14T22:00:00+00:00",
        "long": {"description": "Over", "ask": 0.52},
        "short": {"description": "Under", "ask": 0.50},
    }
    folder.joinpath("polymarket_snapshots.jsonl").write_text(json.dumps(quote) + "\n", encoding="utf-8")
    builds = []
    real_build = settle_module.PolymarketSnapshotStore._build_slug_index
    monkeypatch.setattr(
        settle_module.PolymarketSnapshotStore,
        "_build_slug_index",
        lambda self: builds.append(self.path) or real_build(self),
    )
    closes = []

    def one_ledger(args, config, ledger, **shared):
        probability, _ = settle_module._closing_probability_for_moneyline_pick(
            tmp_path,
            "ncaab",
            SLUG,
            "2026-11-14T23:00:00+00:00",
            "Bbbb",
            "Aaaa",
            "over",
            line=145.5,
            snapshot_stores=shared["snapshot_stores"],
        )
        closes.append(probability)
        return {}

    sport_ledger = SimpleNamespace(path=Path("ncaab.xlsx"))
    monkeypatch.setattr(settle_module, "_settle_all_unsettled", one_ledger)
    monkeypatch.setattr(settle_module, "ESPNClient", SimpleNamespace)
    monkeypatch.setattr(settle_module, "MultiSportPickLedger", lambda *a, **k: sport_ledger)
    monkeypatch.setattr(settle_module, "existing_research_ledgers", lambda *a, **k: [sport_ledger])
    monkeypatch.setattr(settle_module, "_settle_auto_buyer_books", lambda *_: {})
    config = {"project": {"ledger_path": str(tmp_path / "picks.xlsx")}}
    settle_module.run_settle(
        SimpleNamespace(all_unsettled=True), config, None, None, sport_ledger, None, tmp_path
    )

    assert closes == [0.52] * 4  # main, flat, research, gated
    assert len(builds) == 1
