import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from model_prediction.data_sources.polymarket_us import PolymarketUSClient
from model_prediction.portfolio.auto_buyer_ledger import settle_auto_buyer_ledger


@pytest.fixture(autouse=True)
def _no_gateway(monkeypatch):
    """The settle pass asks the public gateway whether a market resolved; these rows settle from ESPN,
    and a real request would share the live buyer's IP rate limit."""
    monkeypatch.setattr(PolymarketUSClient, "market", lambda self, slug: {})


def test_settle_auto_buyer_ledger_grades_ncaab_from_espn(tmp_path: Path):
    j_path = tmp_path / "auto_buyer_ledger.jsonl"

    record = {
        "order_id": "PAPER-test-cbb-1",
        "market_slug": "tsc-cbb-cencon-dart-2026-11-08-140pt5",
        "sport": "NCAAB",
        "market_type": "total",
        "line": 140.5,
        "selection": "over",
        "token_side": "long",
        "away_team": "Central Connecticut Blue Devils",
        "home_team": "Dartmouth Big Green",
        "event_start_utc": "2026-11-08T19:00:00Z",
        "executed_at_utc": "2026-11-08T18:40:00Z",
        "shares": 10.0,
        "entry_price": 0.50,
        "cost_usd": 5.0,
        "unit_value_usd": 5.0,
        "units": 1.0,
        "status": "open",
        "result": "open",
        "fill_known": True,
    }
    j_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    mock_espn = MagicMock()
    mock_espn.scoreboard.return_value = {
        "events": [
            {
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {
                                "homeAway": "away",
                                "team": {"displayName": "Central Connecticut Blue Devils"},
                                "score": "78",
                            },
                            {
                                "homeAway": "home",
                                "team": {"displayName": "Dartmouth Big Green"},
                                "score": "71",
                            },
                        ],
                    }
                ]
            }
        ]
    }

    res = settle_auto_buyer_ledger(data_root=tmp_path, espn=mock_espn)
    assert res["newly_settled"] == 1
    assert res["changes"][0]["to_result"] == "win"
    assert res["changes"][0]["pnl_usd"] == 5.0
    settled_bytes = j_path.read_bytes()
    second = settle_auto_buyer_ledger(data_root=tmp_path, espn=mock_espn)
    assert second["newly_settled"] == 0
    assert second["changes"] == []
    assert j_path.read_bytes() == settled_bytes


def test_settlement_refuses_shared_words_and_multiple_games(tmp_path: Path):
    row = {
        "order_id": "PAPER-ambiguous",
        "market_slug": "test-cbb",
        "sport": "NCAAB",
        "market_type": "moneyline",
        "selection": "away",
        "away_team": "Kansas State Wildcats",
        "home_team": "Kansas Jayhawks",
        "event_start_utc": "2026-11-08T19:00:00Z",
        "shares": 1,
        "entry_price": 0.5,
        "cost_usd": 0.5,
        "status": "open",
        "result": "open",
        "fill_known": True,
    }
    path = tmp_path / "auto_buyer_ledger.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def event(event_id, away, home):
        return {
            "id": event_id,
            "competitions": [
                {
                    "status": {"type": {"completed": True}},
                    "competitors": [
                        {"homeAway": "away", "team": {"displayName": away}, "score": "90"},
                        {"homeAway": "home", "team": {"displayName": home}, "score": "80"},
                    ],
                }
            ],
        }

    espn = MagicMock()
    espn.scoreboard.return_value = {
        "events": [event("wrong", "Oklahoma State Cowboys", "Kansas State Wildcats")]
    }
    assert settle_auto_buyer_ledger(data_root=tmp_path, espn=espn)["newly_settled"] == 0

    espn.scoreboard.return_value = {
        "events": [
            event("one", "Kansas State Wildcats", "Kansas Jayhawks"),
            event("two", "Kansas State Wildcats", "Kansas Jayhawks"),
        ]
    }
    assert settle_auto_buyer_ledger(data_root=tmp_path, espn=espn)["newly_settled"] == 0


def _reversed_neutral_site_board():
    # 2026-11-25, real case: the ledger has Liberty @ Princeton, ESPN lists the neutral-site game
    # the other way round (Princeton away 79, Liberty home 72).
    return {
        "events": [
            {
                "id": "401900001",
                "date": "2026-11-25T21:00Z",
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {"homeAway": "away", "team": {"displayName": "Princeton Tigers"}, "score": "79"},
                            {"homeAway": "home", "team": {"displayName": "Liberty Flames"}, "score": "72"},
                        ],
                    }
                ],
            }
        ]
    }


def _liberty_princeton_row(**overrides):
    row = {
        "order_id": "LIVE-rev-1",
        "sport": "NCAAB",
        "away_team": "Liberty Flames",
        "home_team": "Princeton Tigers",
        "event_start_utc": "2026-11-25T21:00:00Z",
        "executed_at_utc": "2026-11-25T20:30:00Z",
        "shares": 10.0,
        "entry_price": 0.50,
        "cost_usd": 5.0,
        "unit_value_usd": 5.0,
        "units": 1.0,
        "status": "open",
        "result": "open",
        "fill_known": True,
    }
    row.update(overrides)
    return row


def _no_exchange(monkeypatch):
    # ESPN path only: the gateway lookup must neither resolve these rows nor touch the network.
    from model_prediction.data_sources import polymarket_us

    class _Unresolved:
        def market(self, slug):
            return {"status": "MARKET_STATUS_OPEN"}

    monkeypatch.setattr(polymarket_us, "PolymarketUSClient", _Unresolved)


def test_total_settles_when_espn_lists_the_teams_in_reverse_order(tmp_path: Path, monkeypatch):
    _no_exchange(monkeypatch)
    path = tmp_path / "auto_buyer_ledger.jsonl"
    row = _liberty_princeton_row(
        market_slug="test-rev-total",
        market_type="total",
        line=137.5,
        selection="over",
        token_side="long",
    )
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    espn = MagicMock()
    espn.scoreboard.return_value = _reversed_neutral_site_board()
    res = settle_auto_buyer_ledger(data_root=tmp_path, espn=espn)
    assert res["newly_settled"] == 1
    assert res["changes"][0]["to_result"] == "win"  # 79 + 72 = 151 > 137.5
    settled = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    # Scores are stored in the ledger's own orientation: away = Liberty 72, home = Princeton 79.
    assert (settled["away_score"], settled["home_score"]) == (72, 79)


def test_spread_side_is_graded_in_the_ledgers_orientation_when_espn_is_reversed(tmp_path: Path, monkeypatch):
    _no_exchange(monkeypatch)
    path = tmp_path / "auto_buyer_ledger.jsonl"
    away_pick = _liberty_princeton_row(
        order_id="LIVE-rev-away",
        market_slug="test-rev-spread-away",
        market_type="spread",
        line=3.5,
        selection="away",
        token_side="long",
    )
    home_pick = _liberty_princeton_row(
        order_id="LIVE-rev-home",
        market_slug="test-rev-spread-home",
        market_type="spread",
        line=-3.5,
        selection="home",
        token_side="short",
    )
    path.write_text(json.dumps(away_pick) + "\n" + json.dumps(home_pick) + "\n", encoding="utf-8")
    espn = MagicMock()
    espn.scoreboard.return_value = _reversed_neutral_site_board()
    res = settle_auto_buyer_ledger(data_root=tmp_path, espn=espn)
    by_order = {c["order_id"]: c["to_result"] for c in res["changes"]}
    # Liberty +3.5 lost by 7 -> loss; Princeton -3.5 won by 7 -> win.
    assert by_order == {"LIVE-rev-away": "loss", "LIVE-rev-home": "win"}


def _game(event_id, date, away, away_score, home, home_score, completed=True):
    return {
        "id": event_id,
        "date": date,
        "competitions": [
            {
                "status": {"type": {"completed": completed}},
                "competitors": [
                    {"homeAway": "away", "team": {"displayName": away}, "score": away_score},
                    {"homeAway": "home", "team": {"displayName": home}, "score": home_score},
                ],
            }
        ],
    }


def _boards_by_date(boards):
    espn = MagicMock()
    espn.scoreboard.side_effect = lambda league, day: {"events": boards.get(day, [])}
    return espn


def test_yesterdays_reversed_meeting_never_settles_todays_game(tmp_path: Path, monkeypatch):
    # Home-and-home on consecutive days: yesterday Princeton @ Liberty is final, today's
    # Liberty @ Princeton (the row) is still in progress. Yesterday's final must not settle it.
    _no_exchange(monkeypatch)
    path = tmp_path / "auto_buyer_ledger.jsonl"
    row = _liberty_princeton_row(
        market_slug="test-rematch-total", market_type="total", line=137.5, selection="over", token_side="long"
    )
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    espn = _boards_by_date(
        {
            "20261124": [_game("d1", "2026-11-24T21:00Z", "Princeton Tigers", "79", "Liberty Flames", "72")],
            "20261125": [
                _game(
                    "d2",
                    "2026-11-25T21:00Z",
                    "Liberty Flames",
                    "30",
                    "Princeton Tigers",
                    "28",
                    completed=False,
                )
            ],
        }
    )
    res = settle_auto_buyer_ledger(data_root=tmp_path, espn=espn)
    assert res["newly_settled"] == 0
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["status"] == "open"


def test_both_meetings_final_settles_on_the_rows_own_game(tmp_path: Path, monkeypatch):
    _no_exchange(monkeypatch)
    path = tmp_path / "auto_buyer_ledger.jsonl"
    row = _liberty_princeton_row(
        market_slug="test-rematch-final", market_type="total", line=137.5, selection="over", token_side="long"
    )
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    espn = _boards_by_date(
        {
            "20261124": [_game("d1", "2026-11-24T21:00Z", "Princeton Tigers", "79", "Liberty Flames", "72")],
            "20261125": [_game("d2", "2026-11-25T21:00Z", "Liberty Flames", "60", "Princeton Tigers", "70")],
        }
    )
    res = settle_auto_buyer_ledger(data_root=tmp_path, espn=espn)
    assert res["newly_settled"] == 1
    assert res["changes"][0]["to_result"] == "loss"  # today's 60 + 70 = 130 < 137.5
    settled = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert (settled["away_score"], settled["home_score"]) == (60, 70)
