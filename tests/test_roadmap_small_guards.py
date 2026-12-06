"""Small input guards from docs/ROADMAP.md section 4 (2026-12-05)."""

from __future__ import annotations

import json
import logging
import time
from argparse import Namespace
from pathlib import Path

import pytest

_SLUG = "asc-cbb-char-templ-2026-11-11-neg-1pt5"


def test_a_torn_quote_line_does_not_hide_the_complete_line_after_it(tmp_path: Path):
    from model_prediction.portfolio.auto_buyer_ledger import _manual_position_rows

    archive = tmp_path / "odds" / "ncaab" / "2026-11-11"
    archive.mkdir(parents=True)
    good = {"market_slug": _SLUG, "event_start_utc": "2026-11-11T23:00:00Z", "line": -1.5}
    (archive / "polymarket_snapshots.jsonl").write_text(
        '{"market_slug": "' + _SLUG + '", "event_st\n' + json.dumps(good) + "\n", encoding="utf-8"
    )
    snapshot = {
        "positions": {
            _SLUG: {
                "netPosition": "19.1",
                "cost": {"value": "9.55"},
                "marketMetadata": {"title": "CHAR Cougars vs. TEM Owls"},
            }
        }
    }
    (row,) = _manual_position_rows(snapshot, [], tmp_path, "2026-11-11T20:00:00Z")
    assert row["event_start_utc"] == "2026-11-11T23:00:00Z"


@pytest.mark.parametrize("bad", ["abc", "nan", [1]])
def test_quarantine_counts_a_row_with_unreadable_money_without_raising_or_hiding(tmp_path: Path, bad):
    from model_prediction.portfolio import auto_executor

    def settled(cost, hour: int) -> dict:
        return {
            "model_id": "m",
            "status": "settled",
            "result": "loss",
            "cost_usd": cost,
            "pnl_usd": -10.0,
            "settled_at_utc": f"2026-11-20T{hour:02d}:00:00Z",
        }

    # 14 readable losses plus the unreadable one is exactly the 15-pick minimum.
    rows = [settled(10.0, hour) for hour in range(14)] + [settled(bad, 16)]
    (tmp_path / "auto_buyer_ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    info = auto_executor._get_quarantined_underperforming_models(tmp_path)["m"]
    assert info["sample"] == 15 and info["roi"] == -1.0


@pytest.mark.parametrize("value", ["nan", float("inf"), 10**400, "x", None])
def test_dashboard_number_never_returns_a_non_finite_value(value):
    from model_prediction.dashboard.common import _number

    assert _number(value, 7.0) == 7.0


def test_one_bad_tennis_row_does_not_stop_the_rows_after_it(tmp_path: Path, monkeypatch):
    from model_prediction.cli import settle

    class Ledger:
        def rows(self):
            return [
                {
                    "pick_id": p,
                    "status": "open",
                    "league": "TENNIS",
                    "event_start_utc": "2026-01-01T00:00:00Z",
                }
                for p in ("bad", "good")
            ]

    def tennis(row, *_args, **_kwargs):
        if row["pick_id"] == "bad":
            raise KeyError("original_away_team")
        return {"pick_id": "good", "result": "win", "settled": True}

    monkeypatch.setattr(settle, "ledger_path", lambda _config: tmp_path / "picks.xlsx")
    monkeypatch.setattr(settle, "market_odds_snapshot_path", lambda _config: tmp_path / "odds.jsonl")
    monkeypatch.setattr(settle, "_settle_tennis_pick", tennis)
    out = settle._settle_all_unsettled(Namespace(void_postponed=False), {}, Ledger(), espn=object())
    assert [item["pick_id"] for item in out["settled"]] == ["good"]
    assert [item["pick_id"] for item in out["failures"]] == ["bad"]


def test_a_silent_markets_socket_is_logged(caplog):
    from model_prediction.data_sources import polymarket_us_ws as ws

    class Silent:
        def send(self, _message):
            pass

        def recv(self, timeout=None):
            time.sleep(timeout or 0)
            raise TimeoutError

        def close(self):
            pass

    with caplog.at_level(logging.WARNING, logger=ws.__name__):
        result = ws.fetch_ws_books(
            ["a"], deadline_seconds=0.5, connect=lambda *_a: Silent(), auth_headers=dict
        )
    assert result.books == {} and result.failure is None
    assert "returned no book" in caplog.text


def test_manual_snapshot_command_writes_where_the_forecast_reads(tmp_path: Path, monkeypatch):
    from model_prediction.cli import commands

    seen = {}

    class Store:
        @staticmethod
        def for_sport_date(root, sport, day):
            seen["root"] = root
            return type("S", (), {"append": lambda self, _snapshot: None})()

    monkeypatch.setattr(commands, "PolymarketSnapshotStore", Store)
    monkeypatch.setattr(
        commands, "PolymarketUSClient", lambda: type("C", (), {"snapshot": lambda self, slug: {}})()
    )
    monkeypatch.setattr(commands, "_capture_snapshot_root", lambda _config: tmp_path / "runtime")
    commands.cmd_polymarket_snapshot(
        Namespace(slug="s", sport="nba"), {}, None, None, None, None, tmp_path / "checkout"
    )
    assert seen["root"] == tmp_path / "runtime"
