"""``MarketOddsSnapshotStore.closing_quote`` parses the market file once per store, not once per call.

Settlement asked for one closing quote per graded pick and each call parsed the whole 50 MB MLB snapshot file
(0.4 to 1.3 s a call). The index keeps byte offsets per event; these tests pin that every answer, and every error,
is the one the full scan gives.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from model_prediction.data_sources import mlb_market_odds as mod
from model_prediction.data_sources.mlb_market_odds import MarketOddsSnapshotStore
from model_prediction.domain import parse_utc


def _quote(american: int, line: float | None = None) -> dict[str, Any]:
    return {"selection": "home", "line": line, "american_odds": american, "decision_probability": 0.5}


def _line(event: str, observed: str, provider: str = "polymarket_us", **markets: Any) -> str:
    body = {
        "event_id": event,
        "provider": provider,
        "observed_at_utc": observed,
        "markets": markets or {"moneyline": {"home": _quote(-110)}},
    }
    return json.dumps(body, sort_keys=True)


def _reference_closing_quote(path: Path, event_id, event_start_utc, market_type, selection):
    """The scan ``closing_quote`` used before the index, verbatim."""
    if not path.exists():
        return None
    event_start = parse_utc(event_start_utc)
    candidates: list[tuple[datetime, dict[str, Any]]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("event_id") != event_id or item.get("provider") not in mod._CLOSING_PROVIDERS:
                continue
            observed = parse_utc(item["observed_at_utc"])
            if observed > event_start:
                continue
            quote = item.get("markets", {}).get(market_type, {}).get(selection)
            if quote is not None:
                candidates.append((observed, quote))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _slate() -> list[str]:
    start = "2026-10-01T23:00:00Z"
    return [
        _line("e1", "2026-10-01T20:00:00Z", moneyline={"home": _quote(-120), "away": _quote(100)}),
        _line("e2", "2026-10-01T20:05:00Z", moneyline={"home": _quote(-130)}),
        "",
        _line("e1", "2026-10-01T21:00:00Z", moneyline={"home": _quote(-125)}),
        _line(
            "e1", "2026-10-01T22:00:00Z", provider="espn_market_consensus", moneyline={"home": _quote(-126)}
        ),
        _line("e1", "2026-10-01T22:30:00Z", provider="other_book", moneyline={"home": _quote(-999)}),
        _line("e1", start, moneyline={"home": _quote(-127)}),  # observed exactly at the start counts
        _line("e1", "2026-10-02T00:30:00Z", moneyline={"home": _quote(-300)}),  # after the start: ignored
        _line(
            "e1", "2026-10-01T22:00:00Z", moneyline={"home": _quote(-128)}
        ),  # ties the espn line, later in the file
        _line("e3", "2026-10-01T19:00:00Z", total={"over": _quote(-105, 8.5)}),
    ]


QUERIES = [
    ("e1", "2026-10-01T23:00:00Z", "moneyline", "home"),
    ("e1", "2026-10-01T23:00:00Z", "moneyline", "away"),
    ("e1", "2026-10-01T21:30:00Z", "moneyline", "home"),
    ("e1", "2026-10-01T19:00:00Z", "moneyline", "home"),
    ("e2", "2026-10-01T23:00:00Z", "moneyline", "home"),
    ("e3", "2026-10-01T23:00:00Z", "total", "over"),
    ("e3", "2026-10-01T23:00:00Z", "total", "under"),
    ("missing", "2026-10-01T23:00:00Z", "moneyline", "home"),
]


def test_every_answer_is_the_full_scans(tmp_path) -> None:
    path = tmp_path / "market.jsonl"
    _write(path, _slate())
    store = MarketOddsSnapshotStore(path)
    answers = [store.closing_quote(*query) for query in QUERIES]
    assert answers == [_reference_closing_quote(path, *query) for query in QUERIES]
    assert any(answer is not None for answer in answers) and any(answer is None for answer in answers)
    assert answers[0]["american_odds"] == -127 and answers[2]["american_odds"] == -125


def test_the_file_is_parsed_once_for_many_calls(tmp_path, monkeypatch) -> None:
    path = tmp_path / "market.jsonl"
    lines = _slate()
    _write(path, lines)
    store = MarketOddsSnapshotStore(path)
    parsed: list[int] = []
    real_loads = json.loads
    monkeypatch.setattr(
        mod.json, "loads", lambda text, *a, **k: (parsed.append(1), real_loads(text, *a, **k))[1]
    )
    for query in QUERIES * 5:
        store.closing_quote(*query)
    non_blank = sum(1 for line in lines if line.strip())
    # One pass over every line, then only the closing lines of the event asked about (e1 has 6, e2 and e3 one).
    asked = {"e1": 4, "e2": 1, "e3": 2, "missing": 1}
    expected = non_blank + 5 * (asked["e1"] * 6 + asked["e2"] + asked["e3"])
    assert len(parsed) == expected
    assert len(parsed) < non_blank * len(QUERIES) * 5 / 2  # the full scan parsed every line on every call


def test_an_appended_line_is_seen_on_the_next_call(tmp_path) -> None:
    path = tmp_path / "market.jsonl"
    _write(path, _slate())
    store = MarketOddsSnapshotStore(path)
    query = ("e2", "2026-10-01T23:00:00Z", "moneyline", "home")
    assert store.closing_quote(*query)["american_odds"] == -130
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_line("e2", "2026-10-01T22:00:00Z", moneyline={"home": _quote(-150)}) + "\n")
    assert store.closing_quote(*query)["american_odds"] == -150
    assert store.closing_quote(*query) == _reference_closing_quote(path, *query)


def test_a_replaced_file_is_not_answered_from_the_old_index(tmp_path) -> None:
    path = tmp_path / "market.jsonl"
    _write(path, _slate())
    store = MarketOddsSnapshotStore(path)
    query = ("e1", "2026-10-01T23:00:00Z", "moneyline", "home")
    assert store.closing_quote(*query) is not None
    _write(path, [_line("e1", "2026-10-01T20:00:00Z", moneyline={"home": _quote(-111)})])
    assert store.closing_quote(*query)["american_odds"] == -111
    path.unlink()
    assert store.closing_quote(*query) is None


def test_a_malformed_line_anywhere_raises_on_every_call_as_the_scan_does(tmp_path) -> None:
    path = tmp_path / "market.jsonl"
    lines = _slate()
    lines.insert(5, "{not json")
    _write(path, lines)
    store = MarketOddsSnapshotStore(path)
    for _ in range(2):
        with pytest.raises(json.JSONDecodeError):
            store.closing_quote("e3", "2026-10-01T23:00:00Z", "total", "over")
        with pytest.raises(json.JSONDecodeError):
            _reference_closing_quote(path, "e3", "2026-10-01T23:00:00Z", "total", "over")


def test_a_bad_timestamp_only_matters_for_the_event_asked_about(tmp_path) -> None:
    path = tmp_path / "market.jsonl"
    lines = _slate() + [_line("bad", "not-a-time")]
    _write(path, lines)
    store = MarketOddsSnapshotStore(path)
    assert store.closing_quote("e1", "2026-10-01T23:00:00Z", "moneyline", "home") is not None
    with pytest.raises(ValueError):
        store.closing_quote("bad", "2026-10-01T23:00:00Z", "moneyline", "home")
    with pytest.raises(ValueError):
        _reference_closing_quote(path, "bad", "2026-10-01T23:00:00Z", "moneyline", "home")


def test_a_bad_event_start_raises_before_the_file_is_read(tmp_path) -> None:
    path = tmp_path / "market.jsonl"
    _write(path, _slate())
    with pytest.raises(ValueError):
        MarketOddsSnapshotStore(path).closing_quote("e1", "garbage", "moneyline", "home")


def test_a_lone_carriage_return_falls_back_to_the_scan(tmp_path) -> None:
    """Text mode splits a line at a bare CR (so this valid JSON line is two broken ones to the scan, which
    raises); byte offsets would not split it. The index must stand aside and leave the scan's answer."""
    path = tmp_path / "market.jsonl"
    body = _line("e1", "2026-10-01T20:00:00Z", moneyline={"home": _quote(-120)})
    path.write_bytes((body.replace('{"event_id"', '{\r"event_id"', 1) + "\n").encode())
    query = ("e1", "2026-10-01T23:00:00Z", "moneyline", "home")
    with pytest.raises(json.JSONDecodeError):
        _reference_closing_quote(path, *query)
    store = MarketOddsSnapshotStore(path)
    with pytest.raises(json.JSONDecodeError):
        store.closing_quote(*query)
    assert store._closing_index is None


def test_no_file_is_none(tmp_path) -> None:
    assert MarketOddsSnapshotStore(tmp_path / "absent.jsonl").closing_quote(*QUERIES[0]) is None
