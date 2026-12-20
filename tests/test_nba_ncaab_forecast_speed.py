"""Behaviour-preservation tests for the NBA spread / NBA total / NCAAB forecast speed-ups (2026-12-06).

Each test compares the new fast path with the old computation, kept here as a reference, on inputs that
include the awkward cases (tied timestamps, retired rows, an event id shared across sports, malformed
quote rows, a file that grows between two calls).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import pickle
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from model_prediction.domain import EASTERN, League, parse_utc
from model_prediction.features.base import GameRecord
from model_prediction.features.trends import TrendEngine
from model_prediction.ledger import (
    EXPOSURE_TIMEZONE,
    Exposure,
    PickLedger,
    PickStatus,
    is_qualified_row,
)
from model_prediction.models import nba_total_v14
from model_prediction.models.nba_total_v14 import compute_pm_drift
from model_prediction.runtime_ledger_store import RuntimeLedgerStore
from model_prediction.runtime_paths import RuntimePaths
from tests.test_ledger import request as make_request

# --------------------------------------------------------------------------- ledger helpers

NOW = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)  # 10:00 Eastern on 2026-12-06
FAR_START = "2027-01-01T00:00:00+00:00"


def _ledger(tmp_path, sport="mlb", tier="flat", store=None):
    store = store or RuntimeLedgerStore(RuntimePaths.for_test(tmp_path))
    ledger = PickLedger(
        tmp_path / f"{sport}-{tier}.xlsx", tier=tier, mirror=store, authority="sqlite", sport=sport
    )
    return store, ledger


def _row(ledger, *, event, created, units, model, market="total", selection="over", league=None, **extra):
    base = replace(
        make_request(),
        event_id=event,
        event_start_utc=FAR_START,
        model_version=model,
        selection=selection,
        **extra,
    )
    if league is not None:
        base = replace(base, league=league)
    if market != "total":
        base = replace(base, market_type=type(base.market_type)(market))
    return ledger.append_call(base, units, 70, now=created)


def _reference_exposure(ledger, request, now, canonical_team_ids=None) -> Exposure:
    """The pre-change ``PickLedger.exposure``: every live row of the ledger, read in full."""
    current = now
    today = current.astimezone(EXPOSURE_TIMEZONE).date().isoformat()
    daily = league_daily = event = team_daily = 0.0
    request_teams = {request.away_team.casefold(), request.home_team.casefold()}
    if canonical_team_ids:
        request_teams.update(team_id.casefold() for team_id in canonical_team_ids)
    for row in ledger.rows():
        if not is_qualified_row(row) or row["decision"] != "CALL":
            continue
        is_same_bet = (
            row["status"] == PickStatus.OPEN.value
            and row["event_id"] == request.event_id
            and row["market_type"] == request.market_type.value
            and row["selection"] == request.selection.lower()
        )
        units = float(row["units"] or 0)
        try:
            row_day = parse_utc(row["created_at_utc"]).astimezone(EXPOSURE_TIMEZONE).date().isoformat()
        except (KeyError, ValueError):
            row_day = ""
        if row_day == today and not is_same_bet:
            daily += units
            if row["league"] == request.league.value:
                league_daily += units
            row_teams = {
                row["canonical_away_team_id"].casefold(),
                row["canonical_home_team_id"].casefold(),
                row["away_team"].casefold(),
                row["home_team"].casefold(),
                row["original_away_team"].casefold(),
                row["original_home_team"].casefold(),
            }
            if request_teams & row_teams:
                team_daily += units
        if row["event_id"] == request.event_id and not is_same_bet:
            event += units
    return Exposure(daily, league_daily, event, team_daily)


def _populate(ledger):
    """Rows on the exposure day, the day before, ties, an old row of the event and plenty of unrelated old ones."""
    day = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
    # three rows of one run share a created_at_utc (every game of a daily run does)
    _row(ledger, event="evt-A", created=day, units=0.37, model="m-a1")
    _row(ledger, event="evt-B", created=day, units=0.41, model="m-b1")
    _row(ledger, event="evt-C", created=day, units=0.29, model="m-c1")
    # the evening of the same Eastern day, but already the next UTC date
    _row(ledger, event="evt-D", created=datetime(2026, 12, 7, 3, 0, tzinfo=UTC), units=0.53, model="m-d1")
    # yesterday (Eastern) and one more of the request's own event, long ago
    _row(ledger, event="evt-A", created=datetime(2026, 12, 5, 20, 0, tzinfo=UTC), units=0.61, model="m-a2")
    _row(ledger, event="evt-A", created=datetime(2026, 11, 20, 20, 0, tzinfo=UTC), units=0.17, model="m-a3")
    # a retired row of today, and a settled row of the event
    retired = _row(ledger, event="evt-A", created=day, units=0.97, model="m-a4")
    ledger.supersede_open_rows([retired["pick_id"]], "test replacement", allow_staked_removal=True)
    settled = _row(
        ledger, event="evt-A", created=datetime(2026, 12, 4, 18, 0, tzinfo=UTC), units=0.23, model="m-a5"
    )
    ledger.settle(settled["pick_id"], away_score=2, home_score=3)
    for index in range(12):  # unrelated old rows the narrowed read must not decode
        _row(
            ledger,
            event=f"evt-old-{index}",
            created=datetime(2026, 11, 1 + index, 18, 0, tzinfo=UTC),
            units=0.11,
            model=f"m-old-{index}",
        )


@pytest.mark.parametrize("event_id", ["evt-A", "evt-B", "evt-none", "evt-old-3"])
@pytest.mark.parametrize("selection", ["over", "under"])
def test_exposure_matches_the_full_read_and_decodes_fewer_rows(tmp_path, monkeypatch, event_id, selection):
    store, ledger = _ledger(tmp_path)
    _populate(ledger)
    request = replace(make_request(), event_id=event_id, event_start_utc=FAR_START, selection=selection)
    expected = _reference_exposure(ledger, request, NOW, ("NYY", "BOS"))

    decoded: list[int] = []
    real_records = store.records

    def spy(**kwargs):
        found = real_records(**kwargs)
        decoded.append(len(found))
        return found

    monkeypatch.setattr(store, "records", spy)
    got = ledger.exposure(request, now=NOW, canonical_team_ids=("NYY", "BOS"))

    assert got == expected  # exact float equality: same rows, same order, same additions
    live_rows = len(real_records(tier="flat", sport="mlb", exclude_statuses={"superseded", "voided"}))
    assert sum(decoded) < live_rows  # the 12 old unrelated rows were never read


def test_exposure_sees_rows_appended_a_moment_earlier(tmp_path):
    """No snapshot: the second pick of a run is sized with the first pick's units already counted."""
    _store, ledger = _ledger(tmp_path)
    _populate(ledger)
    # selection "under": a stored "over" row of the same event is another bet, not this request's own pending row
    request = replace(make_request(), event_id="evt-E", event_start_utc=FAR_START, selection="under")
    before = ledger.exposure(request, now=NOW)
    _row(ledger, event="evt-E", created=NOW, units=0.77, model="m-e1")
    after = ledger.exposure(request, now=NOW)
    assert after == _reference_exposure(ledger, request, NOW)
    assert after.daily_units == pytest.approx(before.daily_units + 0.77)


def test_exposure_keeps_the_old_path_for_a_request_without_an_event_id(tmp_path):
    _store, ledger = _ledger(tmp_path)
    _populate(ledger)
    request = replace(make_request(), event_id="", event_start_utc=FAR_START)
    assert ledger.exposure(request, now=NOW) == _reference_exposure(ledger, request, NOW)


def test_exposure_ignores_other_sports_even_when_event_ids_collide(tmp_path):
    store, mlb = _ledger(tmp_path, "mlb")
    _, nba = _ledger(tmp_path, "nba", store=store)
    day = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
    _row(mlb, event="shared-1", created=day, units=0.37, model="m-1")
    _row(nba, event="shared-1", created=day, units=0.81, model="m-2")
    _row(nba, event="shared-1", created=datetime(2026, 11, 2, 13, 0, tzinfo=UTC), units=0.43, model="m-3")
    request = replace(make_request(), event_id="shared-1", event_start_utc=FAR_START)
    for ledger in (mlb, nba):
        assert ledger.exposure(request, now=NOW) == _reference_exposure(ledger, request, NOW)


def test_rows_filtered_by_event_id_equal_the_full_filter_and_stay_in_sport(tmp_path, monkeypatch):
    store, mlb = _ledger(tmp_path, "mlb")
    _, nba = _ledger(tmp_path, "nba", store=store)
    _populate(mlb)
    day = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
    _row(nba, event="evt-A", created=day, units=0.5, model="m-nba-a")  # same event id, other sport
    full = [row for row in mlb.rows() if row["event_id"] == "evt-A"]
    seen: list[int] = []
    real_records = store.records

    def spy(**kwargs):
        found = real_records(**kwargs)
        seen.append(len(found))
        return found

    monkeypatch.setattr(store, "records", spy)
    assert mlb.rows(filters={"event_id": "evt-A"}) == full
    assert seen == [len(full)]  # the event's rows only, not the whole slice
    assert all(row["model_version"] != "m-nba-a" for row in mlb.rows(filters={"event_id": "evt-A"}))
    # a filter on anything else still reads, then filters, as before
    assert mlb.rows(filters={"event_id": "evt-A", "status": "open"}) == [
        r for r in full if r["status"] == "open"
    ]


def test_event_reads_use_the_event_index_and_keep_the_full_walk_order(tmp_path):
    store, ledger = _ledger(tmp_path)
    day = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
    for index in range(5):  # one created_at_utc, five rows: ties come back in insertion (rowid) order
        _row(ledger, event="evt-T", created=day, units=0.1 + index / 100, model=f"m-t{index}")
    _row(ledger, event="evt-U", created=day, units=0.2, model="m-u")
    statements: list[str] = []
    store._conn.set_trace_callback(statements.append)
    by_event = ledger._read_unlocked(event_id="evt-T")
    store._conn.set_trace_callback(None)
    assert any("INDEXED BY idx_ledger_records_event" in text for text in statements)
    walk = [row for row in ledger._read_unlocked() if row["event_id"] == "evt-T"]
    assert [row["pick_id"] for row in by_event] == [row["pick_id"] for row in walk]
    assert [row["model_version"] for row in by_event] == [f"m-t{index}" for index in range(5)]


def test_event_reads_still_answer_when_the_event_index_is_missing(tmp_path):
    store, ledger = _ledger(tmp_path)
    day = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
    _row(ledger, event="evt-T", created=day, units=0.3, model="m-t1")
    expected = [row["pick_id"] for row in ledger._read_unlocked(event_id="evt-T")]
    store._conn.execute("DROP INDEX idx_ledger_records_event")
    assert [row["pick_id"] for row in ledger._read_unlocked(event_id="evt-T")] == expected


# --------------------------------------------------------------------------- compute_pm_drift


def _reference_pm_drift(data_root, dates, *, market_slug, contract_line, decision_time):
    """The pre-change ``compute_pm_drift``: scan every day file, line by line, once per call."""
    from model_prediction.runtime_paths import rerouted_data_root

    target_slug = str(market_slug or "").strip()
    target_prefix = target_slug.split("-total-")[0] if "-total-" in target_slug else ""
    quotes = []
    root = rerouted_data_root(data_root)
    for day in sorted(set(dates)):
        path = root / "odds" / "nba" / day / "polymarket_snapshots.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                    obs = parse_utc(str(rec.get("observed_at_utc") or ""))
                    if obs > decision_time:
                        continue
                    if rec.get("market_type") not in ("total", "over_under"):
                        continue
                    q_line = float(rec["line"])
                    if abs(q_line - float(contract_line)) > 1e-6:
                        continue
                    r_ms = str(rec.get("market_slug") or "")
                    r_es = str(rec.get("event_slug") or "")
                    if target_slug and r_ms != target_slug and not (target_prefix and r_es == target_prefix):
                        continue
                    ao = float((rec.get("long") or {}).get("ask"))
                    au = float((rec.get("short") or {}).get("ask"))
                    if not (0.0 < ao < 1.0 and 0.0 < au < 1.0):
                        continue
                    if not 0.90 <= ao + au <= 1.20:
                        continue
                    quotes.append((obs, ao, au))
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
    quotes.sort(key=lambda t: t[0])
    if len(quotes) < 2:
        return 0.0, {"n_quotes": len(quotes)}
    _, ao0, au0 = quotes[0]
    _, ao1, au1 = quotes[-1]
    drift = float(ao1 / (ao1 + au1) - ao0 / (ao0 + au0))
    return drift, {
        "n_quotes": len(quotes),
        "open_observed_at_utc": quotes[0][0].isoformat(),
        "latest_observed_at_utc": quotes[-1][0].isoformat(),
    }


SLUG = "tsc-nba-was-ny-2026-12-06-218pt5"
OTHER = "tsc-nba-lal-okc-2026-12-06-224pt5"


def _q(slug, line, observed, over, under, market_type="total", event_slug=None):
    return {
        "observed_at_utc": observed,
        "market_type": market_type,
        "line": line,
        "market_slug": slug,
        "event_slug": slug.split("-total-")[0] if event_slug is None else event_slug,
        "long": {"ask": over},
        "short": {"ask": under},
    }


def _write_day(root, day, lines):
    path = root / "odds" / "nba" / day / "polymarket_snapshots.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _awkward_lines():
    rows = [
        _q(SLUG, 218.5, "2026-12-06T12:00:00+00:00", 0.50, 0.50),
        _q(OTHER, 224.5, "2026-12-06T12:01:00+00:00", 0.10, 0.90),
        _q(SLUG, 218.5, "2026-12-06T18:00:00+00:00", 0.54, 0.50),
        _q(SLUG, 218.5, "2026-12-06T09:00:00+00:00", 0.47, 0.55),  # ingested late, observed earliest
        _q(SLUG, 218.5, "2026-12-06T19:30:00+00:00", 0.99, 0.99),  # asks that are not two real prices
        _q(SLUG, 218.5, "2026-12-06T19:31:00+00:00", 0.60, 0.30),  # sum below 0.90
        _q(SLUG, 218.5, "2026-12-06T19:32:00+00:00", 0.5, 0.5, market_type="spread"),
        _q(SLUG, 219.5, "2026-12-06T19:33:00+00:00", 0.5, 0.5),  # another line
        _q(
            "renamed-slug",
            218.5,
            "2026-12-06T19:34:00+00:00",
            0.6,
            0.45,
            event_slug="tsc-nba-was-ny-2026-12-06",
        ),
        _q("renamed-slug", 218.5, "2026-12-06T19:35:00+00:00", 0.6, 0.45, event_slug="someone-else"),
        _q(SLUG, 218.5, "2026-12-06T20:00:00+00:00", 0.58, 0.45),  # after the decision below
    ]
    lines = [json.dumps(row) for row in rows]
    lines[3:3] = ["", "not json at all", json.dumps([1, 2, 3]), json.dumps({"observed_at_utc": "x"})]
    lines.append(json.dumps(_q(SLUG, "n/a", "2026-12-06T19:36:00+00:00", 0.5, 0.5)))
    lines.append(json.dumps({**_q(SLUG, 218.5, "2026-12-06T19:37:00+00:00", 0.5, 0.5), "long": None}))
    return lines


@pytest.mark.parametrize("slug", [SLUG, "renamed-slug", None, "", "tsc-nba-zzz-yyy-2026-12-06-218pt5"])
@pytest.mark.parametrize("line", [218.5, 219.5, 224.5, 300.0])
def test_pm_drift_matches_the_line_by_line_scan(tmp_path, slug, line):
    _write_day(tmp_path, "2026-12-05", [json.dumps(_q(SLUG, 218.5, "2026-12-05T20:00:00+00:00", 0.52, 0.50))])
    _write_day(tmp_path, "2026-12-06", _awkward_lines())
    decision = datetime(2026, 12, 6, 19, 45, tzinfo=UTC)
    args = (tmp_path, ["2026-12-06", "2026-12-05", "2026-12-07"])
    kwargs = {"market_slug": slug, "contract_line": line, "decision_time": decision}
    assert compute_pm_drift(*args, **kwargs) == _reference_pm_drift(*args, **kwargs)
    # asked again, and for the game asked about first: still the same answers
    assert compute_pm_drift(*args, **kwargs) == _reference_pm_drift(*args, **kwargs)


@pytest.mark.parametrize("bad", ["naive-decision", "bad-line"])
def test_pm_drift_malformed_arguments_give_no_quotes_like_before(tmp_path, bad):
    _write_day(tmp_path, "2026-12-06", _awkward_lines())
    kwargs = {
        "market_slug": SLUG,
        "contract_line": None if bad == "bad-line" else 218.5,
        "decision_time": datetime(2026, 12, 6, 19, 45)  # noqa: DTZ001 - a naive decision time is the point
        if bad == "naive-decision"
        else NOW,
    }
    assert compute_pm_drift(tmp_path, ["2026-12-06"], **kwargs) == _reference_pm_drift(
        tmp_path, ["2026-12-06"], **kwargs
    )
    assert compute_pm_drift(tmp_path, ["2026-12-06"], **kwargs)[0] == 0.0


def test_pm_drift_parses_a_day_file_once_and_sees_it_grow(tmp_path, monkeypatch):
    path = _write_day(tmp_path, "2026-12-06", _awkward_lines())
    parses: list[str] = []
    real = nba_total_v14._parse_pm_total_quotes

    def counting(p):
        parses.append(str(p))
        return real(p)

    monkeypatch.setattr(nba_total_v14, "_parse_pm_total_quotes", counting)
    kwargs = {
        "market_slug": SLUG,
        "contract_line": 218.5,
        "decision_time": datetime(2026, 12, 6, 23, 0, tzinfo=UTC),
    }
    for _ in range(6):  # six games of one run
        assert compute_pm_drift(tmp_path, ["2026-12-06"], **kwargs) == _reference_pm_drift(
            tmp_path, ["2026-12-06"], **kwargs
        )
    assert len(parses) == 1
    # a capture appends a newer quote between two games of the run: the next game must see it
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_q(SLUG, 218.5, "2026-12-06T21:00:00+00:00", 0.70, 0.35)) + "\n")
    after = compute_pm_drift(tmp_path, ["2026-12-06"], **kwargs)
    assert after == _reference_pm_drift(tmp_path, ["2026-12-06"], **kwargs)
    assert len(parses) == 2


# --------------------------------------------------------------------------- v9.1 trend / Elo shared per call


def _games(count=70):
    teams = ["Boston Celtics", "Miami Heat", "Denver Nuggets", "Utah Jazz"]
    out = []
    for index in range(count):
        day = 1 + index // 2
        month = 10 + (day - 1) // 28
        out.append(
            GameRecord(
                event_id=f"g{index}",
                event_start_utc=f"2026-{month:02d}-{(day - 1) % 28 + 1:02d}T0{index % 2}:00:00+00:00",
                league="NBA",
                away_team=teams[index % 4],
                home_team=teams[(index + 1) % 4],
                away_score=100 + (index * 7) % 23,
                home_score=104 + (index * 5) % 19,
                season_type="regular-season",
            )
        )
    return out


def _v91_engine():
    from model_prediction.config import PROJECT_ROOT
    from model_prediction.models.nba_v91 import NBAStructuralV91Engine

    path = PROJECT_ROOT / "config" / "models" / "research" / "nba-total-margin-v9-1.json"
    return NBAStructuralV91Engine.from_artifact(json.loads(path.read_text(encoding="utf-8")))


def test_v91_components_are_equal_with_a_shared_trend_and_elo_and_built_once(monkeypatch):
    engine, history = _v91_engine(), _games()
    games = [
        SimpleNamespace(
            away_team="Utah Jazz",
            home_team="Denver Nuggets",
            event_start_utc="2027-02-01T01:00:00Z",
            season_type="regular-season",
        ),
        SimpleNamespace(
            away_team="Miami Heat",
            home_team="Boston Celtics",
            event_start_utc="2027-02-01T03:00:00Z",
            season_type="regular-season",
        ),
        SimpleNamespace(
            away_team="Nobody FC",
            home_team="Boston Celtics",
            event_start_utc="2027-02-02T03:00:00Z",
            season_type="regular-season",
        ),
    ]
    plain = [nba_total_v14._v91_game_components(engine, history, g) for g in games]
    builds: list[int] = []
    real = nba_total_v14._v91_history_parts
    monkeypatch.setattr(
        nba_total_v14, "_v91_history_parts", lambda *a, **k: (builds.append(1), real(*a, **k))[1]
    )
    shared = nba_total_v14._V91Shared(engine, history)
    assert builds == []  # nothing is built until a game asks (an empty slate builds nothing)
    assert [nba_total_v14._v91_game_components(engine, history, g, shared) for g in games] == plain
    assert len(builds) == 1


# --------------------------------------------------------------------------- GameRecord.start and TrendEngine.team_trend


def test_game_record_start_is_parsed_once_and_leaves_equality_alone():
    game = _games(2)[0]
    twin = dataclasses.replace(game)
    first = game.start
    assert first == parse_utc(game.event_start_utc) and first.tzinfo is not None
    assert game.start is first  # parsed once
    assert game == twin and hash(game) == hash(twin)  # the cache is not a field
    assert dataclasses.asdict(game) == dataclasses.asdict(twin)
    assert copy.deepcopy(game) == game and pickle.loads(pickle.dumps(game)) == game
    assert pickle.loads(pickle.dumps(game)).start == first
    bad = GameRecord("x", "2026-12-06T10:00:00", "NBA", "a", "b", 1, 2)  # no timezone
    with pytest.raises(ValueError):
        bad.start  # noqa: B018
    with pytest.raises(ValueError):
        bad.start  # noqa: B018 - a failed parse is not remembered as a success


def test_team_trend_is_computed_once_per_team_and_equals_a_fresh_engine():
    history = _games()
    engine = TrendEngine(history, offseason_gap_days=120.0)
    fresh = TrendEngine(history, offseason_gap_days=120.0)
    for team in ("Boston Celtics", "Utah Jazz", "Nobody FC"):
        first = engine.team_trend(team)
        assert first == fresh._compute_team_trend(team)
        assert engine.team_trend(team) is first
    assert engine.team_trend("Boston Celtics") is not engine.team_trend("Utah Jazz")


# --------------------------------------------------------------------------- one registry load per NBA slate


def test_routed_anchor_version_uses_the_registry_it_is_given(monkeypatch):
    from model_prediction.cli import forecast as forecast_cli

    registry = SimpleNamespace(
        champions={"NBA": {"total": "nba-total-v14", "spread": "nba-spread-margin-v9"}}
    )
    monkeypatch.setattr(
        forecast_cli.ProductionModelRegistry, "load", lambda root: pytest.fail("loaded again")
    )
    assert forecast_cli._nba_anchor_routed_version("total", registry) == "nba-total-v14"
    assert forecast_cli._nba_anchor_routed_version("spread", registry) is None
    monkeypatch.setattr(forecast_cli.ProductionModelRegistry, "load", lambda root: registry)
    assert forecast_cli._nba_anchor_routed_version("total") == "nba-total-v14"  # no registry given: loads one


@pytest.mark.parametrize("market", ["spread", "total"])
def test_an_nba_slate_loads_the_registry_once(tmp_path, monkeypatch, market):
    from model_prediction.cli import forecast as forecast_cli

    loads: list[int] = []
    real = forecast_cli.ProductionModelRegistry.load
    monkeypatch.setattr(
        forecast_cli.ProductionModelRegistry, "load", lambda root: (loads.append(1), real(root))[1]
    )
    # v13 builds its player state from untracked box scores, absent in a fresh checkout; no games use it here.
    from model_prediction.models import nba_spread_v13

    monkeypatch.setattr(nba_spread_v13, "_load_or_build_day_state", lambda *args: None)
    slate = getattr(forecast_cli, f"_forecast_nba_{market}_slate")
    result = slate(tmp_path, "2026-12-06", SimpleNamespace(scoreboard=lambda league, day: {"events": []}))
    assert result["sport"] == f"nba_{market}" and result["scheduled_games"] == 0
    assert len(loads) == 1


def test_eastern_zone_is_what_the_exposure_day_uses():
    assert EXPOSURE_TIMEZONE is EASTERN and League.NBA.value == "NBA"
