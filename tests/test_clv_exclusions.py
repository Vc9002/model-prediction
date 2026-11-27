"""Pre-9adde04e NCAAB closes stay in the ledger but leave every CLV pool."""

import pytest

from model_prediction.clv_exclusions import NCAAB_PRE_CLOSE_FIX_CUTOFF_UTC, is_pre_fix_ncaab_close

_PRE = {"league": "NCAAB", "settled_at_utc": "2026-11-20T12:00:00Z", "probability_clv": "+0.010000"}


def test_cutoff_is_the_close_fix_commit_minute():
    assert NCAAB_PRE_CLOSE_FIX_CUTOFF_UTC == "2026-11-21T21:52:00Z"


@pytest.mark.parametrize(
    "row",
    [
        _PRE,
        {**{k: v for k, v in _PRE.items() if k != "league"}, "model_version": "ncaab-total-v6"},
        {**{k: v for k, v in _PRE.items() if k != "league"}, "model_id": "ncaab-spread-v6"},
        {**{k: v for k, v in _PRE.items() if k != "league"}, "sport": "ncaab"},
        {**_PRE, "probability_clv": "", "closing_implied_probability": "0.520000"},
    ],
)
def test_pre_fix_ncaab_close_is_excluded(row):
    assert is_pre_fix_ncaab_close(row)


@pytest.mark.parametrize(
    "row",
    [
        {**_PRE, "settled_at_utc": "2026-11-21T21:53:00Z"},
        {**_PRE, "league": "NBA"},
        {**_PRE, "probability_clv": "", "closing_implied_probability": ""},
        {**_PRE, "probability_clv": None},
        {k: v for k, v in _PRE.items() if k != "settled_at_utc"},
        {**_PRE, "settled_at_utc": ""},
        {**_PRE, "settled_at_utc": "not-a-time"},
        {**_PRE, "settled_at_utc": "2026-11-20T12:00:00"},  # naive: unparseable here
    ],
)
def test_other_rows_are_kept(row):
    assert not is_pre_fix_ncaab_close(row)


def _reader_row(settled_at_utc, clv):
    return {
        "league": "NCAAB",
        "model_version": "ncaab-spread-v6",
        "settled_at_utc": settled_at_utc,
        "probability_clv": clv,
        "market_implied_probability": "0.500000",
        "event_start_utc": "2026-11-20T00:00:00Z",
        "event_id": "e1",
    }


def test_clv_summary_skips_pre_fix_ncaab_closes(monkeypatch):
    from model_prediction.dashboard import picks
    from model_prediction.dashboard.status import _clv_summary

    rows = [
        _reader_row("2026-11-20T12:00:00Z", "+0.000000"),
        _reader_row("2026-11-22T12:00:00Z", "+0.030000"),
    ]
    monkeypatch.setattr(picks, "read_flat_picks", lambda: rows)
    summary = _clv_summary()
    assert summary["count"] == 1
    assert summary["mean_clv_pct"] == 3.0


def test_model_evidence_from_model_ledger_rows_skips_pre_fix_closes():
    from model_prediction.dashboard.evidence import _model_evidence_from_rows

    base = {"model_id": "ncaab-total-v6", "status": "settled", "result": "win", "model_probability": "0.6"}
    rows = [
        {**base, "settled_at_utc": "2026-11-20T12:00:00Z", "probability_clv": "0.000000"},
        {**base, "settled_at_utc": "2026-11-22T12:00:00Z", "probability_clv": "0.020000"},
    ]
    evidence = _model_evidence_from_rows("ncaab-total-v6", rows)
    assert evidence["mean_clv"] == 0.02
    assert evidence["settled"] == 2
