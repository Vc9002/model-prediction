"""Cost pins and equivalence guards for the NFL spread/total forecast speed-up (2026-12-06).

Each fix was measured on the live 2026-12-06 inputs (spread task 45-53 s standalone before, ~5 s after; output
byte-identical, see the notes shipped with the change). These tests keep the two properties apart:

* a cost pin counts the expensive operation (filesystem calls per row, file opens per game, YAML parses per
  check, sha256 per snapshot, event-scoped ledger reads) and fails when the fix is reverted;
* an equivalence guard compares the new code with the old behaviour (an inline copy of the old code where the
  old code is not still reachable) and fails when the shortcut changes an answer.
"""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import yaml

from model_prediction import bans as bans_module
from model_prediction import learned_forward
from model_prediction.audit import AuditLog
from model_prediction.bans import TeamBanList
from model_prediction.cli import forecast as cli_forecast
from model_prediction.cli import forecast_nfl, forecast_nfl_support
from model_prediction.domain import EASTERN, League, parse_utc
from model_prediction.features.base import FeatureStore
from model_prediction.features.nfl_efficiency import NFLEfficiencyMatchup
from model_prediction.ledger import PickLedger
from model_prediction.runtime_ledger_store import LedgerMutation, RuntimeLedgerStore
from model_prediction.runtime_paths import RuntimePaths
from tests.test_cli import _CaptureLedger, _nfl_spread_forecast, _nfl_total_forecast, _wnba_spread_config

DAY = "2026-12-06"
OBSERVED = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)


def _quote(
    *,
    slug: str,
    market_type: str,
    line: float | None,
    long_ask: float,
    short_ask: float,
    team: str | None,
    start: str = "2026-12-06T18:00:00Z",
    observed: str = "2026-12-06T14:00:00.000000Z",
    title: str = "WAS Commanders vs. TEN Titans",
    event_slug: str = "nfl-was-ten-2026-12-06",
    long_description: str = "x",
    short_description: str = "y",
    **extra: Any,
) -> dict[str, Any]:
    row = {
        "event_id": "299418",
        "event_slug": event_slug,
        "event_start_utc": start,
        "event_title": title,
        "league": "NFL",
        "line": line,
        "long": {"ask": long_ask, "bid": long_ask - 0.02, "description": long_description, "price": long_ask},
        "market_id": "1",
        "market_slug": slug,
        "market_state": "MARKET_STATE_OPEN",
        "market_type": market_type,
        "observed_at_utc": observed,
        "provider": "polymarket_us",
        "reconstructed": False,
        "short": {
            "ask": short_ask,
            "bid": short_ask - 0.02,
            "description": short_description,
            "price": short_ask,
        },
        "team": team,
        "timestamp_valid": True,
        "usage": "prospective_executable_bbo",
    }
    row.update(extra)
    return row


def _write_snapshots(data_root: Path, rows: list[dict[str, Any]], day: str = DAY) -> Path:
    path = data_root / "odds" / "nfl" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _many_rows(count: int = 30) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        kind = ("spread", "total", "moneyline")[index % 3]
        rows.append(
            _quote(
                slug=f"x-nfl-was-ten-2026-12-06-{kind}-{index}",
                market_type=kind,
                line=None if kind == "moneyline" else float(index),
                long_ask=0.5,
                short_ask=0.5,
                team="Washington Commanders",
                observed=f"2026-12-06T14:{index:02d}:00.000000Z",
            )
        )
    return rows


# --------------------------------------------------------------------------- archive reader


def test_archive_reader_asks_the_filesystem_once_per_file_not_once_per_row(tmp_path, monkeypatch) -> None:
    snapshot = _write_snapshots(tmp_path, _many_rows(30))
    calls = {"resolve": 0, "is_file": 0}
    real_resolve, real_is_file = Path.resolve, Path.is_file

    def counting_resolve(self, *args, **kwargs):
        calls["resolve"] += self == snapshot
        return real_resolve(self, *args, **kwargs)

    def counting_is_file(self, *args, **kwargs):
        calls["is_file"] += self == snapshot
        return real_is_file(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counting_resolve)
    monkeypatch.setattr(Path, "is_file", counting_is_file)

    rows = cli_forecast._read_polymarket_snapshot_rows(snapshot)

    assert len(rows) == 30 and all("_lineage" in row for row in rows)
    # Once per row (30) before the fix; the reader's own existence checks add a couple of is_file calls.
    assert calls["resolve"] <= 1
    assert calls["is_file"] <= 4


def test_archive_reader_lineage_equals_the_unscoped_per_row_lineage(tmp_path) -> None:
    snapshot = _write_snapshots(tmp_path, _many_rows(9))
    rows = cli_forecast._read_polymarket_snapshot_rows(snapshot)
    for row in rows:
        bare = {key: value for key, value in row.items() if key != "_lineage"}
        assert row["_lineage"] == cli_forecast._canonical_market_snapshot_lineage(bare, snapshot)
    # The scope ends with the read: a later lineage call for another path asks the filesystem afresh.
    assert cli_forecast._ARCHIVE_SCOPE.facts is None
    assert cli_forecast._canonical_market_snapshot_lineage(rows[0], tmp_path / "gone.jsonl") is None


def test_archive_reader_keep_drops_rows_before_paying_for_their_lineage(tmp_path, monkeypatch) -> None:
    snapshot = _write_snapshots(tmp_path, _many_rows(30))
    everything = cli_forecast._read_polymarket_snapshot_rows(snapshot)
    wanted = [row for row in everything if forecast_nfl_support._is_nfl_spread_row(row)]
    assert 0 < len(wanted) < len(everything)

    lineage_calls = []
    real_lineage = cli_forecast._canonical_market_snapshot_lineage

    def counting_lineage(row, archive_path):
        lineage_calls.append(row["market_slug"])
        return real_lineage(row, archive_path)

    monkeypatch.setattr(cli_forecast, "_canonical_market_snapshot_lineage", counting_lineage)
    kept = cli_forecast._read_polymarket_snapshot_rows(snapshot, keep=forecast_nfl_support._is_nfl_spread_row)

    assert kept == wanted  # same rows, same order, same lineage
    assert len(lineage_calls) == len(wanted)  # dropped rows never reached the lineage hash


def test_nfl_row_predicates_equal_the_inline_filters_they_replaced() -> None:
    rows = [
        _quote(slug=slug, market_type=market_type, line=1.5, long_ask=0.5, short_ask=0.5, team=None)
        for slug in (
            "asc-nfl-a-b-2026-12-06-neg-3pt5",
            "tsc-nfl-a-b-2026-12-06-total-44pt5",
            "aec-nfl-a-b-2026-12-06",
            "nfl-a-b-OVERtime-prop",
            "nfl-a-b-Spread-alt",
            "",
        )
        for market_type in ("spread", "total", "over_under", "moneyline", "prop")
    ]
    rows.append({"market_slug": None})
    rows.append({})
    for row in rows:
        old_spread = row.get("market_type") == "spread" or "spread" in str(row.get("market_slug", "")).lower()
        old_total = (
            row.get("market_type") in ("total", "over_under")
            or "total" in str(row.get("market_slug", "")).lower()
            or "over" in str(row.get("market_slug", "")).lower()
        )
        assert forecast_nfl_support._is_nfl_spread_row(row) is old_spread
        assert forecast_nfl_support._is_nfl_total_row(row) is old_total


def test_start_minute_grouping_yields_the_old_candidate_scan_for_every_event() -> None:
    teams = ["Washington Commanders", "Tennessee Titans", "Cincinnati Bengals", "Cleveland Browns", None, ""]
    starts = [
        "2026-12-06T18:00:00Z",
        "2026-12-06T18:00:59Z",
        "2026-12-06T18:01:00Z",
        "2026-12-06T21:25:00Z",
        None,
    ]
    rows = [
        {"team": teams[i % len(teams)], "event_start_utc": starts[(i * 7) % len(starts)], "serial": i}
        for i in range(200)
    ]
    team_matches = learned_forward._team_matches
    matches = forecast_nfl_support._cached_team_match(team_matches)
    groups = forecast_nfl_support._rows_by_start_minute(rows)
    for away, home, event_date in (
        ("Washington Commanders", "Tennessee Titans", "2026-12-06T18:00:00Z"),
        ("Cincinnati Bengals", "Cleveland Browns", "2026-12-06T18:01:30Z"),
        ("Washington Commanders", "Cleveland Browns", "2026-12-06T21:25:00Z"),
        ("Washington Commanders", "Tennessee Titans", "2027-01-01T00:00:00Z"),
    ):
        old = [
            row
            for row in rows
            if (
                team_matches(away, str(row.get("team") or ""))
                or team_matches(home, str(row.get("team") or ""))
            )
            and str(row.get("event_start_utc") or "")[:16] == str(event_date)[:16]
        ]
        new = [
            row
            for row in groups.get(str(event_date)[:16], [])
            if matches(away, str(row.get("team") or "")) or matches(home, str(row.get("team") or ""))
        ]
        assert new == old


def test_cached_team_match_answers_like_the_matcher_and_asks_it_once_per_pair() -> None:
    asked: list[tuple[str, str]] = []

    def matcher(team: str, side: str) -> bool:
        asked.append((team, side))
        return team.casefold() == side.casefold()

    cached = forecast_nfl_support._cached_team_match(matcher)
    pairs = [("Bills", "Bills"), ("Bills", "Jets"), ("Jets", "Jets")] * 50
    assert [cached(*pair) for pair in pairs] == [matcher(*pair) for pair in pairs]  # False answers cached too
    assert len(asked) == 3 + len(pairs)  # 3 cached asks + the comparison's own 150
    asked.clear()
    cached = forecast_nfl_support._cached_team_match(matcher)
    for pair in pairs:
        cached(*pair)
    assert len(asked) == 3


# --------------------------------------------------------------------------- slate end to end (golden)


class _FakeEfficiency:
    source_manifest: ClassVar[dict[str, Any]] = {
        "projected_qbs": {
            "WAS": "Jayden Daniels",
            "TEN": "Will Levis",
            "CIN": "Joe Burrow",
            "CLE": "Deshaun Watson",
        },
        "projected_qb_updated_utc": {k: "2026-12-05T12:00:00+00:00" for k in ("WAS", "TEN", "CIN", "CLE")},
    }

    def covers_last_game(self, team, last_game_date) -> bool:
        return True

    def get_matchup_efficiency(self, *, home_team, away_team, as_of_date, home_qb, away_qb):
        bump = (sum(map(ord, home_team)) % 7) / 100.0
        return NFLEfficiencyMatchup(
            home_team=home_team,
            away_team=away_team,
            home_off_epa=0.04 + bump,
            home_def_epa=-0.02,
            away_off_epa=0.01,
            away_def_epa=0.03 - bump,
            home_qb_tier_adj=0.5,
            away_qb_tier_adj=-0.25,
            home_prior_games=8,
            away_prior_games=8,
        )


def _event(event_id: str, date: str, away: str, home: str, *, spread: float, total: float) -> dict[str, Any]:
    def competitor(side: str, name: str) -> dict[str, Any]:
        return {"homeAway": side, "team": {"displayName": name}}

    return {
        "id": event_id,
        "date": date,
        "competitions": [
            {
                "competitors": [competitor("home", home), competitor("away", away)],
                "venue": {"fullName": "Some Stadium", "indoor": False},
                "odds": [
                    {
                        "provider": {"name": "fixture book"},
                        "spread": spread,
                        "overUnder": total,
                        "pointSpread": {
                            "home": {"close": {"line": f"{spread:+}", "odds": "-110"}},
                            "away": {"close": {"line": f"{-spread:+}", "odds": "-110"}},
                        },
                        "total": {
                            "over": {"close": {"line": f"o{total}", "odds": "-110"}},
                            "under": {"close": {"line": f"u{total}", "odds": "-110"}},
                        },
                    }
                ],
            }
        ],
    }


def _slate_fixture(tmp_path: Path, monkeypatch) -> tuple[Path, SimpleNamespace]:
    """Three games, two of them kicking off in the same minute, with Polymarket rungs for two."""
    was_ten = ("Washington Commanders", "Tennessee Titans")
    cin_cle = ("Cincinnati Bengals", "Cleveland Browns")
    early = "2026-12-06T18:00:00Z"
    rows: list[dict[str, Any]] = []
    for team, line, long_ask, short_ask, observed in (
        ("Washington Commanders", -13.5, 0.395, 0.985, "2026-12-06T14:00:00.000000Z"),  # alternate rung
        ("Washington Commanders", -2.5, 0.55, 0.47, "2026-12-06T13:00:00.000000Z"),  # older capture
        ("Washington Commanders", -2.5, 0.52, 0.50, "2026-12-06T14:30:00.000000Z"),  # newest: the one priced
        ("Washington Commanders", -3.5, 0.60, 0.42, "2026-12-06T14:30:00.000000Z"),
        ("Washington Commanders", -2.5, 0.99, 0.01, "2026-12-06T16:00:00.000000Z"),  # after the decision time
    ):
        slug = f"asc-nfl-was-ten-2026-12-06-neg-{abs(line)}"
        rows.append(
            _quote(
                slug=slug,
                market_type="spread",
                line=line,
                long_ask=long_ask,
                short_ask=short_ask,
                team=team,
                observed=observed,
            )
        )
    rows.append(
        _quote(
            slug="asc-nfl-was-ten-2026-12-06-1h-neg-1pt5",
            market_type="spread",
            line=-1.5,
            long_ask=0.5,
            short_ask=0.5,
            team="Washington Commanders",
        )
    )
    rows.append(
        _quote(
            slug="aec-nfl-was-ten-2026-12-06",
            market_type="moneyline",
            line=None,
            long_ask=0.6,
            short_ask=0.42,
            team="Washington Commanders",
        )
    )
    for line, long_ask, short_ask in ((43.5, 0.58, 0.44), (44.5, 0.51, 0.51), (46.5, 0.40, 0.62)):
        rows.append(
            _quote(
                slug=f"tsc-nfl-was-ten-2026-12-06-total-{line}",
                market_type="total",
                line=line,
                long_ask=long_ask,
                short_ask=short_ask,
                team=None,
            )
        )
    # CIN@CLE starts in the same minute but must never borrow WAS@TEN's rungs.
    rows.append(
        _quote(
            slug="asc-nfl-cin-cle-2026-12-06-neg-6pt5",
            market_type="spread",
            line=-6.5,
            long_ask=0.50,
            short_ask=0.52,
            team="Cincinnati Bengals",
            title="CIN Bengals vs. CLE Browns",
            event_slug="nfl-cin-cle-2026-12-06",
        )
    )
    rows.append(
        _quote(
            slug="tsc-nfl-cin-cle-2026-12-06-total-41pt5",
            market_type="total",
            line=41.5,
            long_ask=0.49,
            short_ask=0.53,
            team=None,
            title="CIN Bengals vs. CLE Browns",
            event_slug="nfl-cin-cle-2026-12-06",
        )
    )
    # Same teams, other kickoff minute: another game's quote, not this one's.
    rows.append(
        _quote(
            slug="asc-nfl-was-ten-2026-12-13-neg-3pt5",
            market_type="spread",
            line=-3.5,
            long_ask=0.5,
            short_ask=0.5,
            team="Washington Commanders",
            start="2026-12-13T18:00:00Z",
        )
    )
    snapshot = _write_snapshots(tmp_path, rows)
    assert snapshot.is_file()

    scoreboard = {
        "events": [
            _event("1001", early, *was_ten, spread=2.5, total=44.5),
            _event(
                "1002", "2026-12-06T21:25:00Z", "Miami Dolphins", "Denver Broncos", spread=3.0, total=38.5
            ),
            _event("1003", early, *cin_cle, spread=6.5, total=41.5),
            _event(
                "1004",
                "2026-12-06T14:00:00Z",
                "Buffalo Bills",
                "New England Patriots",
                spread=-4.0,
                total=40.5,
            ),
        ]
    }
    client = SimpleNamespace(scoreboard=lambda league, game_date: scoreboard)
    monkeypatch.setattr(FeatureStore, "games_before", lambda self, sport, as_of: [])
    monkeypatch.setattr(
        cli_forecast.NFLEfficiencyStore, "get_default", classmethod(lambda cls, *a, **k: _FakeEfficiency())
    )
    monkeypatch.setattr(
        cli_forecast, "_nfl_serving_model_version", lambda market: f"nfl-{market}-structural-v5"
    )
    return tmp_path, client


def _digest(result: dict[str, Any]) -> dict[str, Any]:
    contracts = []
    for contract in result["priced_contracts"]:
        lineage = dict(contract["market_lineage"] or {})
        lineage.pop("market_snapshot_archive_path", None)  # a tmp path
        contracts.append(
            {
                "event_id": contract["event_id"],
                "market_slug": contract["market_slug"],
                "selection": contract["selection"],
                "line": contract["line"],
                "ask": contract["executable_ask"],
                "probability": contract["model_probability"],
                "sportsbook": contract["sportsbook"],
                "lineage": lineage,
                "joint": contract["joint_packet_quote"]
                and {k: v for k, v in contract["joint_packet_quote"].items() if k != "lineage"},
            }
        )
    return {
        "scheduled": result["scheduled_games"],
        "unmatched": result["unmatched"],
        "contracts": contracts,
    }


# Produced by the pre-change code on this fixture (hashes and probabilities included).
EXPECTED_SPREAD_SLATE: Any = {
    "contracts": [
        {
            "ask": 0.5,
            "event_id": "1001",
            "joint": {
                "anchor_team": "Washington Commanders",
                "line": -2.5,
                "long_ask": 0.52,
                "short_ask": 0.5,
            },
            "line": 2.5,
            "lineage": {
                "market_quote_observed_at_utc": "2026-12-06T14:30:00.000000Z",
                "market_quote_provenance": "decision_time_executable_quote",
                "market_quote_reconstructed": False,
                "market_quote_source": "polymarket_us",
                "market_quote_timestamp_valid": True,
                "market_snapshot_hash": "0790f9e26cbdf3054dc1d892be5a27ddd451fc90f6df930b7e5ef8ed14ee214a",
                "market_snapshot_record_id": "0790f9e26cbdf3054dc1d892be5a27ddd451fc90f6df930b7e5ef8ed14ee214a",
            },
            "market_slug": "asc-nfl-was-ten-2026-12-06-neg-2.5",
            "probability": 0.693427,
            "selection": "home",
            "sportsbook": "polymarket_us",
        },
        {
            "ask": 0.5,
            "event_id": "1002",
            "joint": None,
            "line": 3.0,
            "lineage": {},
            "market_slug": "nfl-spread-1002",
            "probability": 0.731671,
            "selection": "home",
            "sportsbook": "espn_consensus",
        },
        {
            "ask": 0.52,
            "event_id": "1003",
            "joint": {"anchor_team": "Cincinnati Bengals", "line": -6.5, "long_ask": 0.5, "short_ask": 0.52},
            "line": 6.5,
            "lineage": {
                "market_quote_observed_at_utc": "2026-12-06T14:00:00.000000Z",
                "market_quote_provenance": "decision_time_executable_quote",
                "market_quote_reconstructed": False,
                "market_quote_source": "polymarket_us",
                "market_quote_timestamp_valid": True,
                "market_snapshot_hash": "96ccfc224a54e689b88f2cfceafc497091ae5211bcaff7c5d540064c3058fcaf",
                "market_snapshot_record_id": "96ccfc224a54e689b88f2cfceafc497091ae5211bcaff7c5d540064c3058fcaf",
            },
            "market_slug": "asc-nfl-cin-cle-2026-12-06-neg-6pt5",
            "probability": 0.812994,
            "selection": "home",
            "sportsbook": "polymarket_us",
        },
    ],
    "scheduled": 4,
    "unmatched": [],
}
EXPECTED_TOTAL_SLATE: Any = {
    "contracts": [
        {
            "ask": 0.51,
            "event_id": "1001",
            "joint": {"line": 44.5, "long_ask": 0.51, "short_ask": 0.51},
            "line": 44.5,
            "lineage": {
                "market_quote_observed_at_utc": "2026-12-06T14:00:00.000000Z",
                "market_quote_provenance": "decision_time_executable_quote",
                "market_quote_reconstructed": False,
                "market_quote_source": "polymarket_us",
                "market_quote_timestamp_valid": True,
                "market_snapshot_hash": "6d5d9f213cdff44fb6d8bf42015f75afce9d6267d76cc55a384dd6439c620263",
                "market_snapshot_record_id": "6d5d9f213cdff44fb6d8bf42015f75afce9d6267d76cc55a384dd6439c620263",
            },
            "market_slug": "tsc-nfl-was-ten-2026-12-06-total-44.5",
            "probability": 0.632681,
            "selection": "over",
            "sportsbook": "polymarket_us",
        },
        {
            "ask": 0.5,
            "event_id": "1002",
            "joint": None,
            "line": 38.5,
            "lineage": {},
            "market_slug": "nfl-total-1002",
            "probability": 0.78621,
            "selection": "over",
            "sportsbook": "espn_consensus",
        },
        {
            "ask": 0.49,
            "event_id": "1003",
            "joint": {"line": 41.5, "long_ask": 0.49, "short_ask": 0.53},
            "line": 41.5,
            "lineage": {
                "market_quote_observed_at_utc": "2026-12-06T14:00:00.000000Z",
                "market_quote_provenance": "decision_time_executable_quote",
                "market_quote_reconstructed": False,
                "market_quote_source": "polymarket_us",
                "market_quote_timestamp_valid": True,
                "market_snapshot_hash": "f55d5779082e643af861e5d9f14d1605cede8750d61bd7059f321a1bd05eb2b0",
                "market_snapshot_record_id": "f55d5779082e643af861e5d9f14d1605cede8750d61bd7059f321a1bd05eb2b0",
            },
            "market_slug": "tsc-nfl-cin-cle-2026-12-06-total-41pt5",
            "probability": 0.713969,
            "selection": "over",
            "sportsbook": "polymarket_us",
        },
    ],
    "scheduled": 4,
    "unmatched": [],
}


def test_spread_slate_prices_the_same_contracts_as_before(tmp_path, monkeypatch) -> None:
    data_root, client = _slate_fixture(tmp_path, monkeypatch)
    result = cli_forecast._forecast_nfl_spread_slate(data_root, DAY, client, observed_at=OBSERVED)
    actual = _digest(result)
    assert actual == EXPECTED_SPREAD_SLATE


def test_total_slate_prices_the_same_contracts_as_before(tmp_path, monkeypatch) -> None:
    data_root, client = _slate_fixture(tmp_path, monkeypatch)
    result = cli_forecast._forecast_nfl_total_slate(data_root, DAY, client, observed_at=OBSERVED)
    actual = _digest(result)
    assert actual == EXPECTED_TOTAL_SLATE


# --------------------------------------------------------------------------- injury snapshots


def _write_injury_snapshot(
    root: Path, stamp: str, *, observed: str, entries: list[dict], bad_hash: bool = False, folder: str = "d1"
) -> Path:
    data = {"observed_at_utc": observed, "entries": entries}
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    payload = dict(data, snapshot_sha256=("0" * 64) if bad_hash else digest)
    path = root / "availability" / "nfl" / "espn_injury_snapshots" / folder / f"{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _old_load_nfl_injuries_known_at(data_root, observed_at):
    """The loader as it was before 2026-12-06: every snapshot hashed, then the newest kept."""
    snap_dir = Path(data_root) / "availability" / "nfl" / "espn_injury_snapshots"
    if not snap_dir.exists():
        return [], None
    candidates = []
    for p in snap_dir.glob("*/*.json"):
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            expected_hash = data.pop("snapshot_sha256", None)
            if (
                not expected_hash
                or hashlib.sha256(
                    json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                != expected_hash
            ):
                continue
            obs = parse_utc(data.get("observed_at_utc", ""))
            if obs <= observed_at:
                candidates.append((obs, data.get("entries", []), expected_hash, str(p)))
        except (json.JSONDecodeError, KeyError, ValueError, OSError):
            continue
    if not candidates:
        return [], None
    candidates.sort(key=lambda c: c[0])
    obs, entries, digest, path = candidates[-1]
    return entries, {"observed_at_utc": obs.isoformat(), "sha256": digest, "path": path}


def _injury_tree(root: Path) -> None:
    for index, hour in enumerate(range(6, 12)):
        _write_injury_snapshot(
            root,
            f"s{index}",
            observed=f"2026-12-06T{hour:02d}:00:00+00:00",
            entries=[{"player": f"p{index}", "status": "Out"}],
        )
    # Newest eligible snapshot is corrupt; one is from the future; one is not even JSON; one has no hash.
    _write_injury_snapshot(
        root, "s6", observed="2026-12-06T12:00:00+00:00", entries=[{"player": "bad"}], bad_hash=True
    )
    _write_injury_snapshot(root, "s7", observed="2026-12-06T20:00:00+00:00", entries=[{"player": "future"}])
    (root / "availability" / "nfl" / "espn_injury_snapshots" / "d1" / "s8.json").write_text(
        "{nope", encoding="utf-8"
    )
    # Same observation time as s5, in a second folder: the tie goes to the later file in glob order.
    _write_injury_snapshot(
        root, "s5b", observed="2026-12-06T11:00:00+00:00", entries=[{"player": "tie"}], folder="d2"
    )


def test_injury_loader_returns_what_the_old_loader_returned(tmp_path) -> None:
    _injury_tree(tmp_path)
    for cutoff in (
        datetime(2026, 12, 6, 5, tzinfo=UTC),  # nothing known yet
        datetime(2026, 12, 6, 9, 30, tzinfo=UTC),
        datetime(2026, 12, 6, 13, tzinfo=UTC),  # newest eligible is the corrupt one
        datetime(2026, 12, 7, tzinfo=UTC),
    ):
        assert forecast_nfl_support._load_nfl_injuries_known_at(
            tmp_path, cutoff
        ) == _old_load_nfl_injuries_known_at(tmp_path, cutoff)


def test_injury_loader_falls_back_past_a_corrupt_newest_snapshot(tmp_path) -> None:
    _write_injury_snapshot(tmp_path, "a", observed="2026-12-06T08:00:00+00:00", entries=[{"player": "older"}])
    _write_injury_snapshot(
        tmp_path, "b", observed="2026-12-06T09:00:00+00:00", entries=[{"player": "newer"}], bad_hash=True
    )
    entries, source = forecast_nfl_support._load_nfl_injuries_known_at(tmp_path, OBSERVED)
    assert entries == [{"player": "older"}]
    assert source is not None and source["observed_at_utc"].startswith("2026-12-06T08:00:00")


def test_injury_loader_hashes_only_until_the_newest_valid_snapshot(tmp_path, monkeypatch) -> None:
    for index in range(8):
        _write_injury_snapshot(
            tmp_path,
            f"s{index}",
            observed=f"2026-12-06T{index + 1:02d}:00:00+00:00",
            entries=[{"player": index}],
        )
    hashed = []
    real_sha256 = hashlib.sha256

    def counting_sha256(*args, **kwargs):
        hashed.append(1)
        return real_sha256(*args, **kwargs)

    monkeypatch.setattr(forecast_nfl_support.hashlib, "sha256", counting_sha256)
    entries, _ = forecast_nfl_support._load_nfl_injuries_known_at(tmp_path, OBSERVED)
    assert entries == [{"player": 7}]
    assert len(hashed) == 1  # eight before the change


# --------------------------------------------------------------------------- moneyline quote scan


def _moneyline_rows() -> list[dict[str, Any]]:
    rows = []
    for hour_minute, ask in (("13:00", 0.55), ("13:30", 0.57), ("14:30", 0.58), ("16:30", 0.99)):
        rows.append(
            _quote(
                slug="aec-nfl-was-ten-2026-12-06",
                market_type="moneyline",
                line=None,
                long_ask=ask,
                short_ask=round(1 - ask, 4),
                team="Washington Commanders",
                observed=f"2026-12-06T{hour_minute}:00Z",
                long_description="Commanders",
                short_description="Titans",
            )
        )
    rows.append(
        _quote(
            slug="aec-nfl-was-ten-2026-12-06-1h-ml",
            market_type="moneyline",
            line=None,
            long_ask=0.7,
            short_ask=0.3,
            team="Washington Commanders",
            observed="2026-12-06T14:45:00Z",
            long_description="Commanders",
            short_description="Titans",
        )
    )
    rows.append(
        _quote(
            slug="asc-nfl-was-ten-2026-12-06-neg-3pt5",
            market_type="spread",
            line=-3.5,
            long_ask=0.5,
            short_ask=0.5,
            team="Washington Commanders",
            long_description="Commanders",
            short_description="Titans",
        )
    )
    rows.append(
        _quote(
            slug="aec-nfl-cin-cle-2026-12-06",
            market_type="moneyline",
            line=None,
            long_ask=0.45,
            short_ask=0.57,
            team="Cincinnati Bengals",
            start="2026-12-06T21:25:00Z",
            observed="2026-12-06T14:00:00Z",
            long_description="Bengals",
            short_description="Browns",
        )
    )
    # A writer that escapes the string (needs a backslash) must still be read as a moneyline row.
    escaped = _quote(
        slug="aec-nfl-cin-cle-2026-12-06",
        market_type="MONEYLINE",
        line=None,
        long_ask=0.47,
        short_ask=0.55,
        team="Cincinnati Bengals",
        start="2026-12-06T21:25:00Z",
        observed="2026-12-06T14:20:00Z",
        long_description="Bengals",
        short_description="Browns",
    )
    return [*rows, escaped]


def _write_moneyline_file(data_root: Path) -> Path:
    path = _write_snapshots(data_root, _moneyline_rows())
    text = path.read_text(encoding="utf-8").replace(
        '"market_type": "MONEYLINE"', '"market_type": "\\u006doneyline"'
    )
    path.write_text(text + "not json\n\n", encoding="utf-8")
    return path


def _candidate(
    away: str, home: str, selection: str, start: str, decided_at: str | None = "2026-12-06T15:00:00Z"
):
    return SimpleNamespace(
        away_team=away,
        home_team=home,
        selection=selection,
        event_start_utc=start,
        model_input_snapshot={"observed_at_utc": decided_at} if decided_at else None,
    )


_CANDIDATES = (
    ("Washington Commanders", "Tennessee Titans", "home", "2026-12-06T18:00:00Z", "2026-12-06T15:00:00Z"),
    ("Washington Commanders", "Tennessee Titans", "away", "2026-12-06T18:00:00Z", "2026-12-06T13:10:00Z"),
    ("Washington Commanders", "Tennessee Titans", "home", "2026-12-06T18:00:00Z", None),
    ("Cincinnati Bengals", "Cleveland Browns", "away", "2026-12-06T21:25:00Z", "2026-12-06T15:00:00Z"),
    ("Cincinnati Bengals", "Cleveland Browns", "home", "2026-12-06T14:00:00Z", None),
    ("Miami Dolphins", "Denver Broncos", "home", "2026-12-06T21:25:00Z", None),
)


# The function as it was before 2026-12-06 (verbatim apart from the names it resolves): every call parses the file.
def _old_match_executable_quote(
    data_root: str | Path,
    sport: str,
    game_date: str,
    candidate: Any,
) -> dict[str, Any] | None:
    """Latest stored executable BBO for a candidate's moneyline side, or None.

    Reads only ``data/odds/{sport}/{date}/polymarket_snapshots.jsonl`` — the
    prospective snapshots captured at slate time. Matching is by team display
    name against the long/short side descriptions. The decision price is the
    ASK of the selected side; midpoint is carried as reference only.
    """
    from model_prediction.snapshot_archives import snapshot_paths

    paths = snapshot_paths(data_root, sport, game_date)
    if not paths:
        return None
    away = candidate.away_team
    home = candidate.home_team
    best: dict[str, Any] | None = None
    matched_slugs: set[str] = set()
    best_path = None
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    snap = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    path.parent.parent.name == "basketball"
                    and str(snap.get("league", "")).casefold() != sport.casefold()
                ):
                    continue
                if snap.get("market_type") != "moneyline":
                    continue
                slug = str(snap.get("market_slug") or "").casefold()
                if any(
                    marker in slug
                    for marker in (
                        "-f5-",
                        "-f3-",
                        "-f7-",
                        "-1st-",
                        "-h1-",
                        "-h2-",
                        "-1h-",
                        "-2h-",
                        "-1q-",
                        "-2q-",
                        "-3q-",
                        "-4q-",
                        "-tt-",
                        "-tt1h-",
                        "-tt2h-",
                    )
                ):
                    continue  # partial-game contracts never price a full-game pick
                long_desc = str((snap.get("long") or {}).get("description", ""))
                short_desc = str((snap.get("short") or {}).get("description", ""))
                # Polymarket uses short nicknames ("Storm"); ESPN uses full display
                # names ("Seattle Storm"). Require the two sides to map uniquely
                # onto the two teams, in either order.
                pairing = (
                    learned_forward._team_matches(away, long_desc)
                    and learned_forward._team_matches(home, short_desc)
                ) or (
                    learned_forward._team_matches(home, long_desc)
                    and learned_forward._team_matches(away, short_desc)
                )
                if not pairing:
                    continue
                observed_at = str(snap.get("observed_at_utc", ""))
                # Decision prices must be pregame. Without this check, capturing
                # BBO snapshots more than once a day (needed so late-day games
                # get a fresher line than a single morning snapshot) would let a
                # later, in-game/post-game snapshot win the "latest wins" compare
                # below for an earlier game that already started.
                try:
                    if not observed_at:
                        continue
                    captured = parse_utc(observed_at)
                    if captured >= parse_utc(candidate.event_start_utc):
                        continue
                    decision_time = (getattr(candidate, "model_input_snapshot", None) or {}).get(
                        "observed_at_utc"
                    )
                    if decision_time and captured > parse_utc(decision_time):
                        continue
                except ValueError:
                    continue
                matched_slugs.add(slug)
                if best is None or observed_at > str(best.get("observed_at_utc", "")):
                    best = snap
                    best_path = path
    if best is None:
        return None
    if len(matched_slugs) > 1:
        # Two distinct contracts matched the same team pair on one date — an
        # MLB doubleheader. Pricing both games off whichever snapshot is
        # newest would mis-price one of them; skip instead of guessing.
        return None
    selected_team = home if candidate.selection == "home" else away
    long_desc = str((best.get("long") or {}).get("description", ""))
    short_desc = str((best.get("short") or {}).get("description", ""))
    matches_long = learned_forward._team_matches(selected_team, long_desc)
    matches_short = learned_forward._team_matches(selected_team, short_desc)
    if matches_long == matches_short:
        # Same-city ambiguity ("New York" matches both sides) or no match at
        # all — the side cannot be resolved uniquely. Never default to long.
        return None
    side_key = "long" if matches_long else "short"
    other_key = "short" if side_key == "long" else "long"
    side = best.get(side_key) or {}
    other = best.get(other_key) or {}
    ask = side.get("ask")
    other_ask = other.get("ask")
    if ask is None or not 0 < float(ask) < 1:
        return None
    no_vig = None
    if other_ask is not None and 0 < float(other_ask) < 1:
        total = float(ask) + float(other_ask)
        if total > 0:
            no_vig = round(float(ask) / total, 6)
    return {
        "market_slug": best.get("market_slug"),
        # Preserve the exact archived record for lineage hashing. The public
        # projection below omits contract identity and depth and is not itself
        # an archived JSON line.
        "_archive_record": best,
        "_archive_path": str(best_path),
        "side": side_key,
        "executable_ask": round(float(ask), 6),
        "midpoint_reference": side.get("midpoint"),
        "no_vig_probability": no_vig,
        "observed_at_utc": best.get("observed_at_utc"),
        "timestamp_valid": bool(best.get("timestamp_valid", False)),
        "provider": "polymarket_us",
        "reconstructed": best.get("reconstructed"),
        "usage": best.get("usage"),
    }


def test_moneyline_scan_matches_the_old_scan_candidate_by_candidate(tmp_path) -> None:
    _write_moneyline_file(tmp_path)
    for scoped in (False, True):
        results = []
        for args in _CANDIDATES:
            candidate = _candidate(*args)
            if scoped:
                with learned_forward.reuse_moneyline_scans():
                    results.append(learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate))
            else:
                results.append(learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate))
        assert any(result is not None for result in results)
        for args, result in zip(_CANDIDATES, results, strict=True):
            assert result == _old_match_executable_quote(tmp_path, "nfl", DAY, _candidate(*args))


def test_moneyline_scan_reads_the_file_once_per_scope_not_once_per_game(tmp_path, monkeypatch) -> None:
    snapshot = _write_moneyline_file(tmp_path)
    opened = []
    real_open = Path.open

    def counting_open(self, *args, **kwargs):
        opened.append(self == snapshot)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)
    candidates = [_candidate(*args) for args in _CANDIDATES]
    with learned_forward.reuse_moneyline_scans():
        for candidate in candidates:
            learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
    assert sum(opened) == 1  # six before the change

    opened.clear()
    for candidate in candidates:  # outside a scope every call still reads the file afresh
        learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
    assert sum(opened) == len(candidates)


def test_moneyline_scan_parses_only_the_lines_that_can_be_moneyline_rows(tmp_path, monkeypatch) -> None:
    snapshot = _write_moneyline_file(tmp_path)
    lines = [line for line in snapshot.read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates = [line for line in lines if '"moneyline"' in line or "\\" in line]
    assert 0 < len(candidates) < len(lines)  # the spread row and the junk line are skippable
    parsed = []
    real_loads = json.loads

    def counting_loads(text, *args, **kwargs):
        parsed.append(1)
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(learned_forward.json, "loads", counting_loads)
    assert (
        learned_forward.match_executable_quote(tmp_path, "nfl", DAY, _candidate(*_CANDIDATES[0])) is not None
    )
    assert len(parsed) == len(candidates)  # every non-blank line before the change


def test_moneyline_scan_scope_never_outlives_its_block_and_sees_new_quotes_after_it(tmp_path) -> None:
    snapshot = _write_moneyline_file(tmp_path)
    candidate = _candidate(*_CANDIDATES[0])
    before = learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
    assert before is not None and before["executable_ask"] == 0.42
    newer = _quote(
        slug="aec-nfl-was-ten-2026-12-06",
        market_type="moneyline",
        line=None,
        long_ask=0.61,
        short_ask=0.40,
        team="Washington Commanders",
        observed="2026-12-06T14:50:00Z",
        long_description="Commanders",
        short_description="Titans",
    )
    with learned_forward.reuse_moneyline_scans():
        first = learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
        with snapshot.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(newer) + "\n")
        pinned = learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
    assert (
        first is not None
        and pinned is not None
        and pinned["executable_ask"] == first["executable_ask"] == 0.42
    )
    after = learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
    assert after is not None and after["executable_ask"] == 0.40
    assert learned_forward._MONEYLINE_SCAN_SCOPE.get() is None


def test_moneyline_scan_hands_each_caller_its_own_archive_record(tmp_path) -> None:
    _write_moneyline_file(tmp_path)
    candidate = _candidate(*_CANDIDATES[0])
    with learned_forward.reuse_moneyline_scans():
        first = learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
        assert first is not None
        pristine = deepcopy(first["_archive_record"])
        first["_archive_record"]["long"]["ask"] = 0.01
        first["_archive_record"]["market_slug"] = "scribbled"
        second = learned_forward.match_executable_quote(tmp_path, "nfl", DAY, candidate)
    assert second is not None and second["_archive_record"] == pristine


# --------------------------------------------------------------------------- ban list


def _ban_config(path: Path, team_input: str) -> None:
    config = {
        "schema_version": "2",
        "team_ban_list": {
            "enabled": True,
            "teams": {"NFL": [team_input]},
            "allowed_reasons": ["manual_governance"],
        },
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def test_ban_list_parses_the_config_once_while_the_file_is_unchanged(tmp_path, registry, monkeypatch) -> None:
    path = tmp_path / "bans-model.yaml"
    _ban_config(path, "Buffalo Bills")
    bans = TeamBanList(path, registry, AuditLog(tmp_path / "events.jsonl"))
    parsed = []
    real_safe_load = yaml.safe_load

    def counting_safe_load(stream):
        parsed.append(1)
        return real_safe_load(stream)

    monkeypatch.setattr(bans_module.yaml, "safe_load", counting_safe_load)
    for _ in range(20):
        _, banned = bans.check(League.NFL, "Buffalo Bills")
        assert banned is True
        _, other = bans.check(League.NFL, "Kansas City Chiefs")
        assert other is False
    assert len(parsed) == 1  # one per check() (40) before the change
    assert bans.list() == bans._entries(bans._load())


def test_ban_list_sees_a_rewrite_that_keeps_the_size_and_the_modification_time(tmp_path, registry) -> None:
    path = tmp_path / "bans-model.yaml"
    _ban_config(path, "Buffalo Bills")
    bans = TeamBanList(path, registry, AuditLog(tmp_path / "events.jsonl"))
    assert bans.check(League.NFL, "Buffalo Bills")[1] is True
    stat = path.stat()
    _ban_config(path, "Chicago Bears")  # "Buffalo Bills" and "Chicago Bears" are the same length
    assert path.stat().st_size == stat.st_size
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert bans.check(League.NFL, "Buffalo Bills")[1] is False
    assert bans.check(League.NFL, "Chicago Bears")[1] is True


def test_ban_list_mutations_stay_visible_to_the_listing(ban_list) -> None:
    assert ban_list.list() == []
    ban_list.add(League.NFL, "Buffalo Bills")
    assert [entry.canonical_name for entry in ban_list.list()] == ["Buffalo Bills"]
    ban_list.remove(League.NFL, "Buffalo Bills")
    assert ban_list.list() == []


# --------------------------------------------------------------------------- ledger event narrowing


def _sqlite_flat_ledger(tmp_path) -> tuple[PickLedger, RuntimeLedgerStore]:
    store = RuntimeLedgerStore(RuntimePaths.for_test(tmp_path))
    ledger = PickLedger(tmp_path / "picks.xlsx", tier="flat", mirror=store, authority="sqlite", sport="nfl")
    ledger.initialize()
    created = "2026-12-06T15:00:00Z"
    # Interleave events and give several rows of one event the very same timestamp.
    for serial, (event_id, market) in enumerate(
        (
            ("e1", "spread"),
            ("e2", "spread"),
            ("e1", "total"),
            ("e1", "moneyline"),
            ("e2", "total"),
            ("e3", "spread"),
            ("e1", "spread_alt"),
        ),
        start=1,
    ):
        pick_id = f"p{serial}"
        store.apply(
            LedgerMutation(
                pick_id=pick_id,
                operation_id=f"op-{pick_id}",
                ledger_tier="flat",
                sport="nfl",
                event_type="append",
                created_at_utc=created,
                event_id=event_id,
                market_type=market,
                selection="home",
                model_id=f"m{serial}",
                units=1.0,
                status="open",
                decision="CALL",
                decision_payload={
                    "pick_id": pick_id,
                    "event_id": event_id,
                    "market_type": market,
                    "selection": "home",
                    "status": "open",
                    "created_at_utc": created,
                },
            )
        )
    return ledger, store


def test_ledger_event_filter_reads_one_event_and_returns_the_full_read_order(tmp_path, monkeypatch) -> None:
    ledger, store = _sqlite_flat_ledger(tmp_path)
    everything = ledger.rows()
    assert [row["event_id"] for row in everything].count("e1") == 4

    seen = []
    real_pick_rows = store.pick_rows

    def spy(**kwargs):
        seen.append(kwargs)
        return real_pick_rows(**kwargs)

    monkeypatch.setattr(store, "pick_rows", spy)
    for event_id in ("e1", "e2", "e3", "nope"):
        narrowed = ledger.rows(filters={"event_id": event_id})
        assert narrowed == [row for row in everything if row["event_id"] == event_id]  # order included
        assert seen[-1]["event_id"] == event_id and seen[-1]["stable_order"] is True
    assert ledger.rows(filters={"event_id": "e1", "market_type": "total"}) == [
        row for row in everything if row["event_id"] == "e1" and row["market_type"] == "total"
    ]
    assert seen[-1]["event_id"] == "e1"


def test_ledger_event_filter_does_not_narrow_when_the_filter_is_not_a_usable_event_id(
    tmp_path, monkeypatch
) -> None:
    ledger, store = _sqlite_flat_ledger(tmp_path)
    seen = []
    real_pick_rows = store.pick_rows
    monkeypatch.setattr(store, "pick_rows", lambda **kwargs: seen.append(kwargs) or real_pick_rows(**kwargs))
    ledger.rows()
    ledger.rows(filters={"market_type": "spread"})
    ledger.rows(filters={"event_id": ""})  # an empty id also matches rows stored without one
    assert [call["event_id"] for call in seen] == [None, None, None]
    assert [call["stable_order"] for call in seen] == [False, False, False]


# --------------------------------------------------------------------------- the sport blocks


def _contracts(forecast: dict[str, Any], count: int) -> dict[str, Any]:
    template = forecast["priced_contracts"][0]
    forecast["priced_contracts"] = [
        {**deepcopy(template), "event_id": f"{template['event_id']}-{index}"} for index in range(count)
    ]
    return forecast


@pytest.mark.parametrize("market", ["spread", "total"])
def test_sport_block_asks_the_champion_registry_once_not_once_per_contract(
    market, monkeypatch, registry, ban_list
) -> None:
    forecast = (
        _nfl_spread_forecast(selection="away", line=-3.5)
        if market == "spread"
        else _nfl_total_forecast(selection="over", line=48.5)
    )
    forecast = _contracts(forecast, 6)
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 9, 13, 14, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, f"_forecast_nfl_{market}_slate", lambda *a, **k: forecast)
    asked = []
    monkeypatch.setattr(
        cli_forecast, "_is_registered_serving_model", lambda *args: asked.append(args) or True
    )
    flat = _CaptureLedger()
    sport_block = getattr(cli_forecast, f"_forecast_nfl_{market}_sport")
    result = sport_block(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=flat,
        main_ledger=None,
    )
    assert result["logged"] == 6 and len(flat.appended) == 6
    assert len(asked) == 1  # six before the change


def test_spread_block_prices_the_moneyline_challenger_inside_one_snapshot_scope(
    monkeypatch, registry, ban_list
) -> None:
    forecast = _contracts(_nfl_spread_forecast(selection="away", line=-3.5), 2)
    monkeypatch.setattr(cli_forecast, "utc_now", lambda: datetime(2026, 9, 13, 14, tzinfo=UTC))
    monkeypatch.setattr(cli_forecast, "_forecast_nfl_spread_slate", lambda *a, **k: forecast)
    scopes = []

    def fake_shadow(**kwargs):
        scopes.append(learned_forward._MONEYLINE_SCAN_SCOPE.get())
        return {"status": "ok", "logged": 0, "skipped": []}

    monkeypatch.setattr(forecast_nfl, "log_nfl_margin_moneyline_shadow", fake_shadow)
    forecast_nfl._forecast_nfl_spread_sport(
        data_root="unused",
        args_date="2026-09-13",
        config=_wnba_spread_config(),
        registry=registry,
        bans=ban_list,
        flat_ledger=_CaptureLedger(),
        main_ledger=None,
    )
    assert len(scopes) == 1 and scopes[0] is not None
    assert learned_forward._MONEYLINE_SCAN_SCOPE.get() is None


def test_eastern_is_still_the_exposure_clock_the_forecast_blocks_assume() -> None:
    # Guards the fixture dates above (15:00Z on 2026-12-06 is the same Eastern day).
    assert OBSERVED.astimezone(EASTERN).date().isoformat() == DAY
