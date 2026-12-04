"""A slate that lists events but yields no market must say so, and why (one 07:00 run captured nothing
and reported ok)."""

from argparse import Namespace
from collections import Counter
from datetime import date
from types import SimpleNamespace

from model_prediction.cli import commands
from model_prediction.data_sources.polymarket_us import PolymarketUSClient

DAY = "2026-12-03"
START = "2026-12-03T23:00:00Z"


def side(side_id, price, long):
    return {"id": side_id, "description": f"s{side_id}", "price": price, "long": long, "team": {"name": "T"}}


def raw_market(market_id, prices=("0.5", "0.5"), kind="SPORTS_MARKET_TYPE_MONEYLINE"):
    return {
        "id": market_id,
        "slug": f"m{market_id}",
        "sportsMarketTypeV2": kind,
        "marketSides": [side(1, prices[0], True), side(2, prices[1], False)],
    }


def raw_event(*markets):
    return {"id": "e", "slug": "e", "startTime": START, "markets": list(markets)}


def test_each_dropped_market_is_counted_by_reason() -> None:
    dropped: Counter = Counter()
    event = raw_event(raw_market(1), raw_market(2, prices=("1", "0")), raw_market(3, kind="NEW_TYPE"))
    kept = PolymarketUSClient._normalize_event(event, "NBA", "America/New_York", dropped)

    assert [m["market_slug"] for m in kept["markets"]] == ["m1"]
    assert dropped == {"not_two_priced_sides": 1, "unknown_market_type": 1}
    PolymarketUSClient._normalize_event(raw_event(), "NBA", "America/New_York", dropped)
    assert dropped["event_without_markets"] == 1


def test_a_league_slate_keeps_why_markets_were_left_out(monkeypatch) -> None:
    client = PolymarketUSClient(client=SimpleNamespace())
    monkeypatch.setattr(client, "events", lambda league: [raw_event(raw_market(1, prices=("1", "0")))])
    monkeypatch.setattr(client, "event", lambda slug: raw_event(raw_market(1, prices=("1", "0"))))
    slate = client.slate("MLB", date.fromisoformat(DAY))

    assert slate[0]["markets"] == []
    assert client.slate_drops == {"MLB": {"not_two_priced_sides": 1}}


def run_slate(monkeypatch, tmp_path, markets, other_leagues=None):
    class FakeClient:
        base_url = "https://example.test"
        client = None

        def __init__(self, *args, **kwargs) -> None:
            self.slate_drops = {"NBA": {"not_two_priced_sides": 2}, "WNBA": {}}

        def sport_slate(self, sport, game_date, timezone_name):
            events = {"NBA": [{"event_id": "n", "markets": markets}], **(other_leagues or {})}
            return SimpleNamespace(events=events, errors={})

    monkeypatch.setattr(commands, "PolymarketUSClient", FakeClient)
    monkeypatch.setattr(commands, "capture_slate_snapshots", lambda *args, **kwargs: {"status": "ok"})
    monkeypatch.setattr(commands, "_open_pick_slugs", lambda root, sport=None: frozenset())
    config = {"project": {"ledger_path": str(tmp_path / "ledger.xlsx")}, "models": {"NBA": {"enabled": True}}}
    args = Namespace(
        provider="polymarket",
        league=None,
        all=False,
        sport="basketball",
        date=DAY,
        timezone="America/New_York",
        no_snapshot_bbo=False,
    )
    return commands._polymarket_slate(args, config)


def test_listed_events_with_no_usable_market_are_an_error(monkeypatch, tmp_path) -> None:
    out = run_slate(monkeypatch, tmp_path, markets=[])

    assert (out["status"], out["reason"], out["event_count"]) == ("error", "no_usable_market", 1)
    assert out["dropped_markets"] == {"NBA": {"not_two_priced_sides": 2}}


def test_a_slate_with_a_market_reports_no_error(monkeypatch, tmp_path) -> None:
    out = run_slate(monkeypatch, tmp_path, markets=[{"market_slug": "m"}])

    assert "status" not in out and "dropped_markets" not in out


def test_a_bare_league_beside_a_healthy_one_is_logged_but_not_an_error(monkeypatch, tmp_path, caplog) -> None:
    healthy = {"EPL": [{"event_id": "e", "markets": [{"market_slug": "m"}]}]}
    out = run_slate(monkeypatch, tmp_path, markets=[], other_leagues=healthy)

    assert "status" not in out
    assert "no usable market in 1 of 2 leagues" in caplog.text
    assert "not_two_priced_sides" in caplog.text
