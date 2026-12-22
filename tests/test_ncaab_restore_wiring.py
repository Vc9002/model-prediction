"""Scheduled-daily NCAAB restore wiring (quick task 261115-1m3, item 4).

The daily job clears every not-yet-started open row before re-forecasting; a pick the refresh
does not replace used to vanish because only ``run_forecast`` restored (24 flat event-markets).
"""

from __future__ import annotations

import dataclasses
import inspect
from datetime import UTC, datetime

import pytest

from model_prediction.domain import League, MarketType, ModelOrigin, PickRequest, iso_utc
from model_prediction.eligibility import EligibilityResult
from model_prediction.entities import CanonicalTeam
from model_prediction.ledger import DuplicatePickError
from model_prediction.main_ledgers import MultiSportPickLedger


def _ncaab_request(
    event_id="g1", selection="home", league=League.NCAAB, market=MarketType.MONEYLINE
) -> tuple[PickRequest, EligibilityResult]:
    request = PickRequest(
        event_start_utc="2099-01-01T00:00:00Z",
        event_id=event_id,
        league=league,
        away_team="Away",
        home_team="Home",
        market_type=market,
        selection="over" if market is MarketType.TOTAL else selection,
        line={MarketType.SPREAD: -3.5, MarketType.TOTAL: 145.5}.get(market),
        sportsbook="polymarket_us_indicative",
        american_odds=-110,
        model_probability=0.6,
        model_uncertainty=0.05,
        model_version="ncaab-spread-v6",
        rationale="test",
        risks="",
        model_origin=ModelOrigin.STATISTICAL_MODEL,
        model_enabled=True,
    )
    away = CanonicalTeam("Away", League.NCAAB, "Away", "AWA", True, None, None, ())
    home = CanonicalTeam("Home", League.NCAAB, "Home", "HOM", True, None, None, ())
    return request, EligibilityResult(
        False, "CALL", "PAPER_CALL_MODEL_UNVALIDATED", 1.0, 60, 0.05, 0.05, away, home
    )


@pytest.fixture
def flat_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PREDICTION_LEDGER_AUTHORITY", "sqlite")
    monkeypatch.delenv("MODEL_PREDICTION_LEDGER_MIRROR", raising=False)
    # The runtime store resolves from data_root.parent; nest it so each test owns its database.
    return MultiSportPickLedger(tmp_path / "root" / "data", flat=True)


def _log_flat(ledger):
    request, eligibility = _ncaab_request()
    return ledger.append_evaluated(request, eligibility, now=datetime(2026, 11, 14, 10, tzinfo=UTC))


def test_refresh_without_replacement_restores_the_pick_every_time(flat_ledger):
    from model_prediction.cli.commands import _clear_today_open, _open_ncaab_rows, _restore_unreplaced_ncaab

    row = _log_flat(flat_ledger)
    for _ in range(2):  # clear -> restore -> clear -> restore must keep the row open
        prior = {"flat": _open_ncaab_rows(flat_ledger)}
        assert [r["pick_id"] for r in prior["flat"]] == [row["pick_id"]]
        assert _clear_today_open(flat_ledger, "2026-11-14", by_event_date=True) == [row["pick_id"]]
        assert _restore_unreplaced_ncaab({"flat": flat_ledger}, prior, []) == {"flat": 1}
        assert [r["status"] for r in flat_ledger.rows()] == ["open"]


def test_declined_slot_is_not_resurrected_by_restore(flat_ledger):
    from model_prediction.cli.commands import _clear_today_open, _open_ncaab_rows, _restore_unreplaced_ncaab

    row = _log_flat(flat_ledger)
    prior = {"flat": _open_ncaab_rows(flat_ledger)}
    _clear_today_open(flat_ledger, "2026-11-14", by_event_date=True)
    declined = [("NCAAB", "g1", "moneyline")]
    assert _restore_unreplaced_ncaab({"flat": flat_ledger}, prior, declined) == {"flat": 0}
    assert flat_ledger.rows() == []
    assert row["pick_id"] not in [r["pick_id"] for r in flat_ledger.rows()]


@pytest.mark.parametrize("deferred", [False, True])
def test_retire_and_restore_still_export_every_row(flat_ledger, deferred):
    """Both read only the rows they need; the workbook must still hold all the others."""
    from contextlib import nullcontext

    from model_prediction.ledger import defer_sqlite_xlsx_exports

    voided = _log_league(flat_ledger, League.NCAAB, "g0")
    flat_ledger.void(voided["pick_id"], "test")  # a non-open row on an event neither call touches
    _log_league(flat_ledger, League.NCAAB, "g2")
    row = _log_league(flat_ledger, League.NCAAB, "g1")
    sport_ledger = flat_ledger._ledger_for_pick_id(row["pick_id"])
    scope = defer_sqlite_xlsx_exports if deferred else nullcontext

    def states(rows):
        return sorted((item["event_id"], item["status"]) for item in rows)

    with scope():
        assert flat_ledger.supersede_open_rows([row["pick_id"]], "test", True) == [row["pick_id"]]
    assert (
        states(sport_ledger.export_rows())
        == states(sport_ledger.rows())
        == [("g0", "settled"), ("g2", "open")]
    )
    with scope():
        assert flat_ledger.restore_unreplaced_picks([row]) == [row["pick_id"]]
    expected = [("g0", "settled"), ("g1", "open"), ("g2", "open")]
    assert states(sport_ledger.export_rows()) == states(sport_ledger.rows()) == expected


def test_deferred_restore_leaves_a_replaced_slot_retired(flat_ledger):
    """The per-event read must see a replacement on any of the prior rows' events, not only the first."""
    from model_prediction.ledger import defer_sqlite_xlsx_exports

    first = _log_league(flat_ledger, League.NCAAB, "g1")
    second = _log_league(flat_ledger, League.NCAAB, "g2")
    with defer_sqlite_xlsx_exports():
        flat_ledger.supersede_open_rows([first["pick_id"], second["pick_id"]], "test", True)
        # A newer model version takes g2's slot: the unique index alone would let the old row reopen.
        request, eligibility = _ncaab_request("g2")
        flat_ledger.append_evaluated(
            dataclasses.replace(request, model_version="challenger"),
            eligibility,
            now=datetime(2026, 11, 14, 11, tzinfo=UTC),
        )
        assert flat_ledger.restore_unreplaced_picks([first, second]) == [first["pick_id"]]


def test_scheduled_daily_path_captures_before_clearing_and_restores_after_forecasts():
    """run_daily is too heavy to execute here; pin the wiring that was missing.

    Before the fix only run_forecast called restore, so the scheduled daily job silently
    dropped every NCAAB pick its refresh did not replace (24 flat event-markets).
    """
    from model_prediction.cli import daily

    source = inspect.getsource(daily.run_daily)
    capture = source.index("_restorable_open_rows(ledger, config)")
    clear = source.index("_clear_today_open(ledger, args.date")
    forecasts = source.index("research_futures_map = {")
    evaluated = source.index("_evaluated_slots(forecast_result, restore_prior)")
    restore = source.index("_restore_unreplaced(")
    candidates_pop = source.index('result.pop("candidates", None)')
    settlement = source.index("if args.skip_settlement:")
    assert capture < clear < forecasts < evaluated < restore < candidates_pop < settlement
    # The clear spans every league, so the capture must not be NCAAB-only any more.
    assert "_open_ncaab_rows" not in source


# ---------------------------------------------------------------- every enabled league (261115-g9j)

NBA_CONFIG = {"models": {"NBA": {}, "NCAAB": {}, "MLB": {"daily_forecast_enabled": False}}}


def _log_league(ledger, league, event_id="n1", market=MarketType.MONEYLINE):
    request, eligibility = _ncaab_request(event_id=event_id, league=league, market=market)
    return ledger.append_evaluated(request, eligibility, now=datetime(2026, 11, 14, 10, tzinfo=UTC))


def test_capture_spans_enabled_leagues_and_skips_switched_off_ones(flat_ledger):
    from model_prediction.cli.commands import _restorable_open_rows

    _log_league(flat_ledger, League.NBA, "nba1")
    _log_league(flat_ledger, League.NCAAB, "cb1")
    _log_league(flat_ledger, League.MLB, "mlb1")  # daily_forecast_enabled: false in the config
    _log_league(flat_ledger, League.WNBA, "w1")  # no models.WNBA entry in the config
    captured = {row["league"] for row in _restorable_open_rows(flat_ledger, NBA_CONFIG)}
    assert captured == {"NBA", "NCAAB"}


def test_unreplaced_nba_pick_comes_back_after_the_daily_clear(flat_ledger):
    from model_prediction.cli.commands import (
        _clear_today_open,
        _evaluated_slots,
        _restorable_open_rows,
        _restore_unreplaced,
    )

    row = _log_league(flat_ledger, League.NBA, "nba1")
    prior = {"flat": _restorable_open_rows(flat_ledger, NBA_CONFIG)}
    _clear_today_open(flat_ledger, "2026-11-14", by_event_date=True)
    assert flat_ledger.rows() == []
    # The task errored: its result evaluated nothing, so the slot is reopened.
    excluded = _evaluated_slots({"nba": {"status": "error", "candidates": []}}, prior)
    assert _restore_unreplaced({"flat": flat_ledger}, prior, excluded) == {"flat": 1}
    assert [r["pick_id"] for r in flat_ledger.rows()] == [row["pick_id"]]


def test_slot_a_run_evaluated_but_did_not_emit_is_not_resurrected(flat_ledger):
    from model_prediction.cli.commands import (
        _clear_today_open,
        _evaluated_slots,
        _restorable_open_rows,
        _restore_unreplaced,
    )

    _log_league(flat_ledger, League.NBA, "nba1", MarketType.MONEYLINE)
    _log_league(flat_ledger, League.NBA, "nba2", MarketType.SPREAD)
    _log_league(flat_ledger, League.NBA, "nba3", MarketType.TOTAL)
    prior = {"flat": _restorable_open_rows(flat_ledger, NBA_CONFIG)}
    _clear_today_open(flat_ledger, "2026-11-14", by_event_date=True)
    results = {
        # Moneyline evaluated (candidates); spread priced (priced_contracts); total never seen.
        "nba": {"candidates": [{"event_id": "nba1", "market_type": "moneyline"}]},
        "nba_spread": {"priced_contracts": [{"event_id": "nba2", "market_type": "spread"}]},
        "nba_total": {"status": "error"},
    }
    excluded = _evaluated_slots(results, prior)
    assert {slot[1:] for slot in excluded} == {("nba1", "moneyline"), ("nba2", "spread")}
    assert _restore_unreplaced({"flat": flat_ledger}, prior, excluded) == {"flat": 1}
    assert [r["event_id"] for r in flat_ledger.rows()] == ["nba3"]


def test_gate_declined_ncaab_slot_stays_retired_next_to_a_restored_nba_pick(flat_ledger):
    from model_prediction.cli.commands import _clear_today_open, _restorable_open_rows, _restore_unreplaced

    _log_league(flat_ledger, League.NBA, "nba1")
    _log_league(flat_ledger, League.NCAAB, "cb1")
    prior = {"flat": _restorable_open_rows(flat_ledger, NBA_CONFIG)}
    _clear_today_open(flat_ledger, "2026-11-14", by_event_date=True)
    declined = [("NCAAB", "cb1", "moneyline")]
    assert _restore_unreplaced({"flat": flat_ledger}, prior, declined) == {"flat": 1}
    assert [r["league"] for r in flat_ledger.rows()] == ["NBA"]


# ---------------------------------------------------------------- ET run date vs UTC timestamps (2026-11-25)
# run_daily.ps1 passes the US-Eastern date; created_at_utc / event_start_utc are UTC. Timestamps below are the
# real 2026-11-23 slate (runs.db daily runs; ledger_records ncaab-spread-v7, event 248488).

RUN_1930 = datetime(2026, 11, 24, 0, 30, 1, tzinfo=UTC)  # 19:30 ET 11-23
RUN_2100 = datetime(2026, 11, 24, 2, 0, 1, tzinfo=UTC)  # 21:00 ET 11-23, still --date 2026-11-23
RUN_0030 = datetime(2026, 11, 24, 5, 30, 1, tzinfo=UTC)  # 00:30 ET 11-24, --date 2026-11-24
LATE_CREATED = datetime(2026, 11, 24, 0, 44, 16, 895371, tzinfo=UTC)  # 19:44 ET 11-23
LATE_TIP = datetime(2026, 11, 24, 4, 30, tzinfo=UTC)  # 23:30 ET 11-23
POST_MIDNIGHT_TIP = datetime(2026, 11, 24, 6, 0, tzinfo=UTC)  # 01:00 ET 11-24


def _at(monkeypatch, now: datetime) -> None:
    from model_prediction.cli import commands

    monkeypatch.setattr(commands, "utc_now", lambda: now)


def _log_at(ledger, created, tip, *, league=League.NCAAB, market=MarketType.SPREAD, event_id="248488"):
    request, eligibility = _ncaab_request(event_id=event_id, league=league, market=market)
    request = dataclasses.replace(request, event_start_utc=iso_utc(tip))
    return ledger.append_evaluated(request, eligibility, now=created)


class _Rows:
    """Bare ledger: rows plus a supersede that reports what it was asked to retire."""

    def __init__(self, rows: list[dict[str, str]]) -> None:
        self._rows = rows

    def rows(self) -> list[dict[str, str]]:
        return [dict(r) for r in self._rows]

    def supersede_open_rows(self, ids, **_kwargs):
        return list(ids)


def _row(created: str, event: str, pick_id: str = "p") -> dict[str, str]:
    return {
        "pick_id": pick_id,
        "status": "open",
        "league": "NCAAB",
        "created_at_utc": created,
        "event_start_utc": event,
    }


def test_2100_run_reprices_the_1944_pick_for_a_2330_tip(flat_ledger, monkeypatch):
    # The 21:00 ET run (--date 2026-11-23) must retire the 19:44 ET pick (00:44Z on 11-24) so the same-line
    # re-price lands. Prefix matching saw "2026-11-24" on both timestamps, kept the row, and the ledger's
    # duplicate key (event, market, |line|, book, model) rejected the re-price.
    from model_prediction.cli.commands import _clear_today_open

    old = _log_at(flat_ledger, LATE_CREATED, LATE_TIP)
    _at(monkeypatch, RUN_2100)
    assert _clear_today_open(flat_ledger, "2026-11-23", by_event_date=True) == [old["pick_id"]]
    new = _log_at(flat_ledger, datetime(2026, 11, 24, 2, 10, 54, tzinfo=UTC), LATE_TIP)
    assert [r["pick_id"] for r in flat_ledger.rows()] == [new["pick_id"]]


def test_without_the_clear_the_same_line_reprice_is_a_duplicate(flat_ledger):
    # Why a missed clear freezes the row: the re-price at the same line is refused.
    _log_at(flat_ledger, LATE_CREATED, LATE_TIP)
    with pytest.raises(DuplicatePickError):
        _log_at(flat_ledger, datetime(2026, 11, 24, 2, 10, 54, tzinfo=UTC), LATE_TIP)


def test_post_midnight_tip_priced_on_the_prior_slate_is_repriced_by_its_slate(flat_ledger, monkeypatch):
    # A 01:00 ET 11-24 tip on an ESPN 2026-11-23 slate, priced by the 19:30 ET run: the 21:00 ET run of the
    # same slate re-prices it, matched through the pick's ET creation date.
    from model_prediction.cli.commands import _clear_today_open

    row = _log_at(
        flat_ledger, datetime(2026, 11, 24, 0, 35, tzinfo=UTC), POST_MIDNIGHT_TIP, league=League.NBA
    )
    _at(monkeypatch, RUN_2100)
    assert _clear_today_open(flat_ledger, "2026-11-23", by_event_date=True) == [row["pick_id"]]


def test_next_date_run_that_does_not_reforecast_a_post_midnight_tip_restores_it(flat_ledger, monkeypatch):
    # The 00:30 ET 11-24 run matches the same row by its ET event date but forecasts the 11-24 ESPN slate,
    # which does not list it. Nothing evaluates the slot, so restore reopens the original row untouched.
    from model_prediction.cli.commands import (
        _clear_today_open,
        _evaluated_slots,
        _restorable_open_rows,
        _restore_unreplaced,
    )

    row = _log_at(flat_ledger, RUN_2100, POST_MIDNIGHT_TIP, league=League.NBA, event_id="nba-late")
    prior = {"flat": _restorable_open_rows(flat_ledger, NBA_CONFIG)}
    _at(monkeypatch, RUN_0030)
    assert _clear_today_open(flat_ledger, "2026-11-24", by_event_date=True) == [row["pick_id"]]
    excluded = _evaluated_slots(
        {"nba": {"candidates": [{"event_id": "other", "market_type": "spread"}]}}, prior
    )
    assert _restore_unreplaced({"flat": flat_ledger}, prior, excluded) == {"flat": 1}
    (restored,) = flat_ledger.rows()
    assert (restored["pick_id"], restored["status"]) == (row["pick_id"], "open")
    assert restored["created_at_utc"] == row["created_at_utc"]


@pytest.mark.parametrize(
    ("run_date", "created", "event", "cleared"),
    [
        # The 11-23 slate's 19:44 ET pick for a 23:30 ET tip: a 2026-11-24 run never touches it.
        ("2026-11-24", "2026-11-24T00:44:16.895371Z", "2026-11-24T04:30:00Z", False),
        ("2026-11-23", "2026-11-24T00:44:16.895371Z", "2026-11-24T04:30:00Z", True),
        # Created 18:16 ET 11-23 (23:16Z): one ET date either way.
        ("2026-11-23", "2026-11-23T23:16:30.495832Z", "2026-11-24T04:30:00Z", True),
        ("2026-11-22", "2026-11-23T23:16:30.495832Z", "2026-11-24T04:30:00Z", False),
        # A pick written the day before its game is matched by event date only.
        ("2026-11-24", "2026-11-23T16:00:00Z", "2026-11-24T23:00:00Z", True),
        # EDT (UTC-4): 00:35 EDT 7-26 is 7-26, not 7-25; 00:30 EDT 7-27 is 7-27.
        ("2026-07-26", "2026-07-26T04:35:00Z", "2026-07-27T17:05:00Z", True),
        ("2026-07-25", "2026-07-26T04:35:00Z", "2026-07-27T17:05:00Z", False),
        ("2026-07-26", "2026-07-25T16:00:00Z", "2026-07-27T04:30:00Z", False),
        ("2026-07-26", "2026-07-25T16:00:00Z", "2026-07-27T03:30:00Z", True),
        # Unparseable or naive timestamps never match, even when their text starts with the date.
        ("2026-11-23", "2026-11-23T20:00:00", "2026-11-25T04:30:00Z", False),
        ("2026-11-23", "2026-11-23", "2026-11-25T04:30:00Z", False),
    ],
)
def test_clear_matches_eastern_dates_of_parsed_timestamps(monkeypatch, run_date, created, event, cleared):
    from model_prediction.cli.commands import _clear_today_open

    _at(monkeypatch, datetime(2026, 7, 1, tzinfo=UTC))  # nothing below has started
    assert _clear_today_open(_Rows([_row(created, event)]), run_date, by_event_date=True) == (
        ["p"] if cleared else []
    )


def test_created_arm_alone_without_by_event_date(monkeypatch):
    from model_prediction.cli.commands import _clear_today_open

    _at(monkeypatch, datetime(2026, 11, 23, 12, tzinfo=UTC))
    late = _Rows([_row("2026-11-24T00:44:16.895371Z", "2026-11-26T04:30:00Z")])
    assert _clear_today_open(late, "2026-11-23") == ["p"]
    assert _clear_today_open(late, "2026-11-24") == []
    assert _clear_today_open(late, "2026-11-24", by_event_date=True) == []


# ---------------------------------------------------------------- kickoff between the clear and the log
# Real 2026-11-27 NCAAF loss (run daily-20261127T200002Z): picks written 18:55Z were retired at ~20:00Z while
# the game was still ahead, the logging step ran at 20:34:48Z, after the 20:30Z kickoff, and rejected the
# replacement as started. The slot counted as "evaluated", so nothing reopened the pick.

PRIOR_LOGGED = datetime(2026, 11, 27, 18, 55, 6, tzinfo=UTC)
CLEARED = datetime(2026, 11, 27, 20, 0, 2, tzinfo=UTC)
TIP = datetime(2026, 11, 27, 20, 30, tzinfo=UTC)
LOGGING = datetime(2026, 11, 27, 20, 34, 48, tzinfo=UTC)
RACE_CONFIG = {"models": {"NBA": {}, "NCAAF": {"min_edge": 0.02}}, "project": {}, "bankroll": {}}


def _clear_before_kickoff(monkeypatch, flat_ledger, league):
    """One pregame Main and Flat pick, captured and then retired while the game is still ahead."""
    from model_prediction.cli import commands

    main_ledger = MultiSportPickLedger(flat_ledger.data_root)
    ledgers = {"main": main_ledger, "flat": flat_ledger}
    picks = {
        tier: _log_at(ledger, PRIOR_LOGGED, TIP, league=league, event_id="401856759")["pick_id"]
        for tier, ledger in ledgers.items()
    }
    prior = {tier: commands._restorable_open_rows(ledger, RACE_CONFIG) for tier, ledger in ledgers.items()}
    _at(monkeypatch, CLEARED)
    for ledger in ledgers.values():
        commands._clear_today_open(ledger, "2026-11-27", by_event_date=True)
        assert ledger.rows() == []
    return ledgers, prior, picks


def _assert_reopened(ledgers, prior, picks, results):
    from model_prediction.cli.commands import _evaluated_slots, _restore_unreplaced

    assert _restore_unreplaced(ledgers, prior, _evaluated_slots(results, prior)) == {"main": 1, "flat": 1}
    for tier, ledger in ledgers.items():
        assert [(r["pick_id"], r["status"]) for r in ledger.rows()] == [(picks[tier], "open")]


def test_ncaaf_pick_comes_back_when_the_game_kicks_off_before_the_logging_step(flat_ledger, monkeypatch):
    from model_prediction.cli import forecast
    from model_prediction.models import college_football

    ledgers, prior, picks = _clear_before_kickoff(monkeypatch, flat_ledger, League.NCAAF)
    slate = {
        "model_code_hash": "test",
        "priced_contracts": [
            {"event_id": "401856759", "event_start_utc": iso_utc(TIP), "market_type": "spread"}
        ],
    }
    monkeypatch.setattr(college_football, "build_cfb_slate", lambda **_kwargs: slate)
    monkeypatch.setattr(forecast, "utc_now", lambda: LOGGING)
    result = forecast._forecast_cfb_sport(
        data_root=flat_ledger.data_root,
        args_date="2026-11-27",
        config=RACE_CONFIG,
        flat_ledger=ledgers["flat"],
        main_ledger=ledgers["main"],
    )
    assert result["skipped"] == [{"event_id": "401856759", "reason": "event_started"}]
    _assert_reopened(ledgers, prior, picks, {"ncaaf": result})


def test_nba_spread_pick_comes_back_when_the_game_tips_before_the_logging_step(flat_ledger, monkeypatch):
    from model_prediction.cli import forecast

    ledgers, prior, picks = _clear_before_kickoff(monkeypatch, flat_ledger, League.NBA)
    contract = {
        "event_id": "401856759",
        "event_start_utc": iso_utc(TIP),
        "away_team": "Away",
        "home_team": "Home",
        "market_type": "spread",
        "selection": "home",
        "line": -4.5,
        "executable_ask": 0.5,
        "model_probability": 0.55,
        "model_uncertainty": 0.05,
        "model_version": "nba-spread-margin-v9",
        "model_artifact_hash": "test",
        "market_slug": "test",
        "rationale": "test",
        "observed_at_utc": iso_utc(CLEARED),
    }
    monkeypatch.setattr(forecast, "utc_now", lambda: LOGGING)
    result = forecast._log_basketball_spread_picks(
        league=League.NBA,
        forecast={"priced_contracts": [contract]},
        tag="nba_spread",
        edge_gated=True,
        min_edge=0.05,
        max_disagreement=0.1,
        config=RACE_CONFIG,
        registry=None,
        bans=None,
        main_ledger=ledgers["main"],
        flat_ledger=ledgers["flat"],
    )
    assert [item["event_id"] for item in result["skipped"]] == ["401856759"]
    _assert_reopened(ledgers, prior, picks, {"nba_spread": result})


@pytest.mark.parametrize(
    ("key", "reason", "evaluated"),
    [
        ("skipped", "event_started", False),
        ("errors", "ValueError: cannot create a call after the event has started", False),
        ("skipped", "market_disagreement_exceeds_limit", True),
        # Rejected before pricing, so it never reaches priced_contracts; not a logging-time signal.
        ("skipped", "missing_identity_or_event_started", True),
    ],
)
def test_only_a_start_rejection_makes_a_priced_slot_restorable(key, reason, evaluated):
    from model_prediction.cli.commands import _evaluated_slots

    prior = {"flat": [{"league": "NBA", "event_id": "e1", "market_type": "spread"}]}
    results = {
        "nba_spread": {
            "priced_contracts": [{"event_id": "e1", "market_type": "spread"}],
            key: [{"event_id": "e1", "reason": reason}],
        }
    }
    assert _evaluated_slots(results, prior) == ([("NBA", "e1", "spread")] if evaluated else [])


def test_a_start_rejection_in_one_task_does_not_reopen_a_slot_another_task_decided():
    from model_prediction.cli.commands import _evaluated_slots

    prior = {"flat": [{"league": "NBA", "event_id": "e1", "market_type": m} for m in ("moneyline", "spread")]}
    results = {
        "nba": {"candidates": [{"event_id": "e1", "market_type": "moneyline"}]},
        "nba_spread": {
            "priced_contracts": [{"event_id": "e1", "market_type": "spread"}],
            "skipped": [{"event_id": "e1", "reason": "event_started"}],
        },
    }
    assert _evaluated_slots(results, prior) == [("NBA", "e1", "moneyline")]


def test_a_v10_serving_start_rejection_leaves_the_slot_restorable():
    # nba-anchor-v10 serving lists every game it looked at in ``candidates``, no-calls included, and
    # reports the validate failure in ``skipped`` behind its own "rejected: " prefix.
    from model_prediction.cli.commands import _evaluated_slots
    from model_prediction.domain import EVENT_STARTED_ERROR

    prior = {"flat": [{"league": "NBA", "event_id": e, "market_type": "total"} for e in ("late", "nocall")]}
    results = {
        "nba_total": {
            "priced_contracts": [],
            "candidates": [{"event_id": e, "market_type": "total"} for e in ("late", "nocall")],
            "skipped": [
                {"event_id": "late", "reason": f"rejected: {EVENT_STARTED_ERROR}"},
                {"event_id": "nocall", "reason": "NO_CALL_ANCHOR_MISSING"},
            ],
        }
    }
    assert _evaluated_slots(results, prior) == [("NBA", "nocall", "total")]


def test_a_task_that_reports_a_contract_count_instead_of_a_list_does_not_break_the_restore():
    # darts_forward returns ``priced_contracts`` as a number; iterating it raised after the clear.
    from model_prediction.cli.commands import _evaluated_slots

    prior = {"flat": [{"league": "NBA", "event_id": "e1", "market_type": "moneyline"}]}
    results = {
        "darts": {"priced_contracts": 3, "errors": 1},
        "nba": {"candidates": [{"event_id": "e1", "market_type": "moneyline"}]},
    }
    assert _evaluated_slots(results, prior) == [("NBA", "e1", "moneyline")]
