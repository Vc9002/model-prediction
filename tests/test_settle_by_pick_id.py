"""Settlement reads the open rows, then one row per graded pick, and nothing else.

Before: ``_settle_all_unsettled`` called ``ledger.rows()`` (every non-retired row of every sport, each
JSON payload decoded) and every ``settle`` / ``void`` re-read the whole tier-and-sport slice again.
After: the pass asks for open rows only and each mutation reads its own pick by the primary key.

The equivalence tests run one synthetic slate twice, once through the current code and once through the
"legacy" read path (no ``open_rows``, no pick-scoped read, which is what the code did before), and
require identical ledger rows, mirror event chain, audit log, XLSX exports and model-ledger workbooks.
They also assert that the narrow path was actually taken, so a silent fall back to the full read cannot
pass them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from model_prediction import audit as audit_module
from model_prediction import ledger as ledger_module
from model_prediction import model_ledger as model_ledger_module
from model_prediction import runtime_ledger_store as store_module
from model_prediction.cli import settle as settle_module
from model_prediction.ledger import FIELDNAMES, LEDGER_SCHEMA_VERSION, PickLedger, defer_sqlite_xlsx_exports
from model_prediction.main_ledgers import MAIN_LEDGER_SPORTS, MultiSportPickLedger, ledger_mirror
from model_prediction.model_ledger import ModelLedger, defer_model_ledger_writes, model_id_for
from model_prediction.runtime_ledger_store import RuntimeLedgerStore, event_payload
from model_prediction.runtime_paths import RuntimePaths
from model_prediction.xlsx_ledger import read_xlsx_rows

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
CREATED_BASE = datetime(2026, 12, 4, 8, 0, tzinfo=UTC)


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class _Game:
    name: str
    start_hours: float  # relative to NOW
    status: str | None  # ESPN status name; None means the scoreboard has no such event
    completed: bool
    away: int
    home: int
    spread: float  # the home line
    total: float
    first_inning: tuple[int, int] | None = None
    blank_event_id: bool = False
    bad_start: bool = False


# Outcomes, in one slate: a push on both spread and total, a home win, an away win, a postponement
# (voided), a stale unfinished game (voided after 7 days), a fresh unfinished one (pending), a stale and a
# fresh game ESPN does not list, a future game, a bad start stamp (a failure) and a row with no event id
# (matched by team names, the NULL arm of the open-row query).
GAMES = (
    _Game("push", -10, "STATUS_FINAL", True, 98, 101, -3.0, 199.0),
    _Game("home", -9, "STATUS_FINAL", True, 90, 110, -7.5, 195.5),
    _Game("away", -8, "STATUS_FINAL", True, 105, 99, -2.5, 210.5),
    _Game("postponed", -7, "STATUS_POSTPONED", False, 0, 0, -1.5, 200.5),
    _Game("stale_unfinished", -24 * 8, "STATUS_IN_PROGRESS", False, 50, 40, -1.5, 190.5),
    _Game("fresh_unfinished", -2, "STATUS_IN_PROGRESS", False, 20, 22, -4.5, 205.5),
    _Game("stale_missing", -24 * 8, None, False, 0, 0, -1.5, 200.5),
    _Game("fresh_missing", -2, None, False, 0, 0, -1.5, 200.5),
    _Game("future", 5, "STATUS_SCHEDULED", False, 0, 0, -1.5, 200.5),
    _Game("bad_start", -6, "STATUS_FINAL", True, 100, 90, -1.5, 180.5, bad_start=True),
    _Game("no_event_id", -5, "STATUS_FINAL", True, 88, 91, -2.5, 170.5, blank_event_id=True),
)
# MLB first-inning markets: graded off the first-inning linescore, which ESPN may not carry.
FIRST_INNING_GAMES = (
    _Game("nrfi_scored", -9, "STATUS_FINAL", True, 4, 3, -1.5, 8.5, first_inning=(1, 0)),
    _Game("nrfi_scoreless", -8, "STATUS_FINAL", True, 4, 3, -1.5, 8.5, first_inning=(0, 0)),
    _Game("nrfi_unreported", -2, "STATUS_FINAL", True, 4, 3, -1.5, 8.5),
    _Game("nrfi_unreported_stale", -40, "STATUS_FINAL", True, 4, 3, -1.5, 8.5),
)

# (tier, sport) slices of the slate. Main and Flat deliberately share pick ids and event ids: one decision
# is logged to both tiers, and the primary key is (pick_id, ledger_tier).
SLICES = (("main", "nba"), ("main", "ncaab"), ("flat", "nba"), ("flat", "ncaab"), ("flat", "mlb"))
SMALL_SLICES = (("main", "nba"), ("flat", "ncaab"), ("flat", "mlb"))
TINY_SLICES = (("main", "nba"), ("flat", "ncaab"))
MODEL_LEDGERS_SEEDED = ("nba-spread-baseline", "ncaab-total-v6")


def _event_id(sport: str, game: _Game) -> str:
    return "" if game.blank_event_id else f"{sport}-{game.name}"


def _team(sport: str, game: _Game, side: str) -> str:
    return f"{sport} {game.name} {side}"


def _row(
    *,
    pick_id: str,
    sport: str,
    game: _Game,
    market: str,
    selection: str,
    line: float | None,
    model: str,
    created: datetime,
    status: str = "open",
) -> dict[str, str]:
    row = dict.fromkeys(FIELDNAMES, "")
    start = "not-a-date" if game.bad_start else _iso(NOW + timedelta(hours=game.start_hours))
    line_text = "" if line is None else str(line)
    row.update(
        {
            "pick_id": pick_id,
            "created_at_utc": _iso(created),
            "event_start_utc": start,
            "event_id": _event_id(sport, game),
            "league": sport.upper(),
            "away_team": _team(sport, game, "away"),
            "home_team": _team(sport, game, "home"),
            "original_away_team": _team(sport, game, "away"),
            "original_home_team": _team(sport, game, "home"),
            "market_type": market,
            "selection": selection,
            "line": line_text,
            "decision_line": line_text,
            "sportsbook": "polymarket_us",
            "american_odds": "-110",
            "decision_american_odds": "-110",
            "decimal_odds": "1.909091",
            "decision_decimal_odds": "1.909091",
            "market_implied_probability": "0.520000",
            "decision_raw_implied_probability": "0.520000",
            "market_probability_at_decision": "0.520000",
            "model_probability": "0.560000",
            "edge": "0.040000",
            "units": "1.00",
            "model_version": model,
            "rationale": "synthetic settlement slate",
            "decision": "CALL",
            "reason_code": "QUALIFIED",
            "status": status,
            "review_status": "not_applicable",
            "ledger_schema_version": LEDGER_SCHEMA_VERSION,
        }
    )
    return row


def _slice_rows(tier: str, sport: str, games: tuple[_Game, ...]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for index, game in enumerate(games):
        # One created_at per game: ties inside a game, across sports and across tiers. The no-event-id
        # game ties with the "home" game, so the NULL and non-NULL arms of the open-row query collide.
        created = CREATED_BASE + timedelta(minutes=1 if game.blank_event_id else index)
        if sport == "mlb":
            specs = [
                ("nrfi", "nrfi", None, "model-a"),
                ("yrfi", "under", None, "model-b"),
                ("total", "over", game.total, "model-a"),
            ]
        else:
            specs = [
                ("spread", "home", game.spread, "model-a"),
                ("spread", "away", -game.spread, "model-b"),
                ("total", "over", game.total, "model-a"),
                ("total", "under", game.total, "model-b"),
            ]
        for number, (market, selection, line, model) in enumerate(specs):
            pick_id = f"{sport}-{game.name}-{number}"
            rows.append(
                _row(
                    pick_id=pick_id,
                    sport=sport,
                    game=game,
                    market=market,
                    selection=selection,
                    line=line,
                    model=model,
                    created=created,
                )
            )
    # Rows that are not open: never read, never touched.
    first = games[0]
    for kind, status in (
        ("settled", "settled"),
        ("old", "superseded"),
        ("gone", "removed"),
        ("shelf", "archived"),
    ):
        row = _row(
            pick_id=f"{sport}-{kind}",
            sport=sport,
            game=first,
            market="total",
            selection="over",
            line=first.total,
            model=f"model-{kind}",
            created=CREATED_BASE - timedelta(days=1),
            status=status,
        )
        if status == "settled":
            row.update({"result": "win", "pnl_units": "0.9200", "away_score": "100", "home_score": "101"})
        rows.append(row)
    return rows


def _scoreboard_events(sports: tuple[str, ...], games: tuple[_Game, ...]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for sport in sports:
        for game in games:
            if game.status is None:
                continue
            start = _iso(NOW + timedelta(hours=game.start_hours))
            competitors = []
            for side, score, name in (
                ("away", game.away, _team(sport, game, "away")),
                ("home", game.home, _team(sport, game, "home")),
            ):
                competitor: dict[str, Any] = {
                    "homeAway": side,
                    "score": str(score),
                    "team": {"id": f"{sport}-{game.name}-{side}", "displayName": name},
                }
                if game.first_inning is not None:
                    value = game.first_inning[0 if side == "away" else 1]
                    competitor["linescores"] = [{"period": 1, "value": value}]
                competitors.append(competitor)
            events.append(
                {
                    "id": f"{sport}-{game.name}",
                    "date": start,
                    "competitions": [
                        {
                            "date": start,
                            "status": {"type": {"name": game.status, "completed": game.completed}},
                            "competitors": competitors,
                        }
                    ],
                }
            )
    return events


class _FakeESPN:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    def scoreboard(self, league: str, game_day: str) -> dict[str, Any]:
        return {"events": self.events}


class _Clock:
    """Advances one second per call, so two runs that make the same calls stamp the same times."""

    def __init__(self) -> None:
        self.calls = itertools.count()

    def __call__(self) -> datetime:
        return NOW + timedelta(seconds=next(self.calls))


def install_determinism(patch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    for module in (ledger_module, audit_module, model_ledger_module, settle_module, store_module):
        if hasattr(module, "utc_now"):
            patch.setattr(module, "utc_now", clock)
    patch.setenv("MODEL_PREDICTION_LEDGER_AUTHORITY", "sqlite")
    patch.setenv("MODEL_PREDICTION_SKIP_DOTENV", "1")
    patch.delenv("MODEL_PREDICTION_RUNTIME_ROOT", raising=False)
    # Contract resolution would reach Polymarket; a row ESPN does not list must simply stay unmatched.
    patch.setattr(settle_module, "_settle_by_resolution", lambda *args, **kwargs: None)


def install_legacy_reads(patch: pytest.MonkeyPatch) -> None:
    """Put the read path back to what it was: every row read, the full list handed to the export."""
    for owner in (MultiSportPickLedger, PickLedger):
        if hasattr(owner, "open_rows"):
            patch.delattr(owner, "open_rows")
    patch.setattr(ledger_module, "_sqlite_xlsx_export_deferred", lambda: False)


class _Slate:
    """One synthetic ledger root: seeded rows, model-ledger workbooks, the fake scoreboard."""

    def __init__(
        self,
        tmp_path: Path,
        games: tuple[_Game, ...],
        mlb_games: tuple[_Game, ...],
        slices: tuple[tuple[str, str], ...],
        *,
        research: bool,
    ) -> None:
        self.tmp_path = tmp_path
        self.slices = slices
        self.with_research = research
        self.repo = tmp_path / "repo"
        self.data_root = self.repo / "data"
        self.data_root.mkdir(parents=True)
        self.games = games
        self.mlb_games = mlb_games
        self.config = {
            "project": {
                "ledger_path": str(self.data_root / "picks.xlsx"),
                "market_odds_snapshot_path": str(tmp_path / "market_odds_snapshots.jsonl"),
            }
        }
        self.main = MultiSportPickLedger(self.data_root)
        self.flat = MultiSportPickLedger(self.data_root, flat=True)
        self.research = PickLedger(
            self.data_root / "research" / "nba.xlsx",
            audit_path=self.data_root / "events.jsonl",
            model_ledgers_dir=self.data_root / "model_ledgers",
            tier="research",
            mirror=ledger_mirror(self.data_root),
            authority="sqlite",
            sport="nba",
        )
        self._seed()
        events = _scoreboard_events(("nba", "ncaab"), games) + _scoreboard_events(("mlb",), mlb_games)
        self.espn = _FakeESPN(events)

    def _games_for(self, sport: str) -> tuple[_Game, ...]:
        return self.mlb_games if sport == "mlb" else self.games

    def _seed(self) -> None:
        rng = random.Random(11)
        rows: list[tuple[PickLedger, dict[str, str]]] = []
        for tier, sport in self.slices:
            owner = (self.main if tier == "main" else self.flat)._ledger_for_league(sport)
            for row in _slice_rows(tier, sport, self._games_for(sport)):
                rows.append((owner, row))
        if self.with_research:
            for row in _slice_rows("research", "nba", self.games):
                rows.append((self.research, row))
        # Rows of a sport MAIN_LEDGER_SPORTS does not list: settlement must not reach them.
        for tier in ("main", "flat"):
            stranger = PickLedger(
                self.data_root / "sports" / "cricket" / f"{tier}.xlsx",
                audit_path=self.data_root / "events.jsonl",
                model_ledgers_dir=self.data_root / "model_ledgers",
                tier=tier,
                mirror=ledger_mirror(self.data_root),
                authority="sqlite",
                sport="cricket",
            )
            rows.append(
                (
                    stranger,
                    _row(
                        pick_id="cricket-open",
                        sport="cricket",
                        game=self.games[0],
                        market="total",
                        selection="over",
                        line=1.5,
                        model="model-a",
                        created=CREATED_BASE,
                    ),
                )
            )
        # Insertion order is not created_at order, so rowid and timestamp disagree like a real ledger's.
        rng.shuffle(rows)
        # The no-event-id rows go first among their created_at ties: rowid then orders them before the
        # rows the NOT NULL arm returns.
        rows.sort(key=lambda item: 0 if item[1]["event_id"] == "" and item[1]["status"] == "open" else 1)
        for owner, row in rows:
            owner._mirror_row(row, "append", f"op-append-{row['pick_id']}")
        self._seed_model_ledgers(rows)

    def _seed_model_ledgers(self, rows: list[tuple[PickLedger, dict[str, str]]]) -> None:
        # Two workbooks are enough to see settlement grade (and leave alone) model-ledger rows; the
        # spool folds them in once, since rewriting a workbook per prediction is what makes this slow.
        seen: set[tuple[str, ...]] = set()
        with defer_model_ledger_writes():
            for owner, row in rows:
                if row["status"] != "open" or owner.sport == "cricket":
                    continue
                model_id = model_id_for(row["league"], row["market_type"], row["model_version"])
                key = (
                    model_id or "",
                    row["event_id"],
                    row["market_type"],
                    row["line"],
                    row["selection"],
                    row["model_version"],
                )
                if model_id not in MODEL_LEDGERS_SEEDED or key in seen:
                    continue
                seen.add(key)
                ModelLedger(self.data_root / "model_ledgers" / f"{model_id}.xlsx").append_prediction(
                    {
                        "event_id": row["event_id"],
                        "market_type": row["market_type"],
                        "line": row["line"],
                        "selection": row["selection"],
                        "model_version": row["model_version"],
                        "model_id": model_id,
                    },
                    prediction_id="pred-" + "-".join(part or "none" for part in key[1:]),
                )

    def settle(self, ledger: Any, **kwargs: Any) -> dict[str, Any]:
        args = argparse.Namespace(all_unsettled=True, void_postponed=True)
        output = settle_module._settle_all_unsettled(
            args, self.config, ledger, espn=self.espn, scoreboard_cache={}, **kwargs
        )
        # Wall-clock laps per league: the set of leagues differs by design (no rows read, no lap).
        output.pop("seconds_by_league", None)
        return output

    def settle_everything(self) -> dict[str, Any]:
        output = {"main": self.settle(self.main), "flat": self.settle(self.flat)}
        if self.with_research:
            output["research"] = self.settle(self.research)
        return output

    # ------------------------------------------------------------------ evidence

    def db(self) -> sqlite3.Connection:
        conn = sqlite3.connect(RuntimePaths.resolve(repo_root=self.repo).ledgers_db)
        conn.row_factory = sqlite3.Row
        return conn

    def snapshot(self) -> dict[str, Any]:
        conn = self.db()
        try:
            records = [
                {
                    key: (json.loads(value) if key.endswith("_json") and value else value)
                    for key, value in dict(r).items()
                }
                for r in conn.execute("SELECT * FROM ledger_records ORDER BY ledger_tier, sport, pick_id")
            ]
            chain = [
                {
                    **{key: r[key] for key in ("sequence", "pick_id", "event_type", "event_time_utc")},
                    "payload_json": event_payload(conn, r),
                    **{key: r[key] for key in ("previous_hash", "event_hash")},
                }
                for r in conn.execute("SELECT * FROM ledger_events ORDER BY sequence")
            ]
        finally:
            conn.close()
        audit_path = self.data_root / "events.jsonl"
        audit_lines = audit_path.read_text(encoding="utf-8").splitlines() if audit_path.exists() else []
        audit_log = [
            {
                key: value
                for key, value in json.loads(line).items()
                if key not in {"event_id", "previous_hash", "event_hash"}
            }
            for line in audit_lines
            if line.strip()
        ]
        workbooks = {
            str(path.relative_to(self.data_root)).replace("\\", "/"): read_xlsx_rows(path)[1]
            for path in sorted(self.data_root.glob("**/*.xlsx"))
            if "model_ledgers" not in path.parts
        }
        models = {
            path.name: ModelLedger(path).rows()
            for path in sorted((self.data_root / "model_ledgers").glob("*.xlsx"))
        }
        return {
            "records": records,
            "mirror_chain": chain,
            "audit": audit_log,
            "exports": workbooks,
            "model_ledgers": models,
        }


def _slate(tmp_path: Path, size: str) -> _Slate:
    """``tiny`` keeps one case of every kind in seconds; ``small`` and ``full`` take minutes of workbook
    rewriting (marked slow)."""
    if size == "full":
        return _Slate(tmp_path, GAMES, FIRST_INNING_GAMES, SLICES, research=True)
    if size == "small":
        games = (GAMES[0], GAMES[1], GAMES[3], GAMES[4], GAMES[5], GAMES[8], GAMES[9], GAMES[10])
        return _Slate(tmp_path, games, FIRST_INNING_GAMES[:3:2], SMALL_SLICES, research=True)
    games = (GAMES[0], GAMES[3], GAMES[5], GAMES[8], GAMES[9], GAMES[10])
    return _Slate(tmp_path, games, (), TINY_SLICES, research=False)


def _run_slate(
    tmp_path: Path, *, legacy: bool, deferred: bool, size: str = "tiny"
) -> tuple[dict, dict, _Slate]:
    with pytest.MonkeyPatch.context() as patch:
        install_determinism(patch)
        if legacy:
            install_legacy_reads(patch)
        slate = _slate(tmp_path, size)
        if deferred:
            with defer_sqlite_xlsx_exports():
                output = slate.settle_everything()
        else:
            output = slate.settle_everything()
        return output, slate.snapshot(), slate


def _compare(name: str, new: Any, old: Any) -> None:
    assert new == old, f"{name} differs between the pick-id read and the full read"


@pytest.mark.parametrize(
    "deferred",
    [True, pytest.param(False, marks=pytest.mark.slow)],  # one XLSX rewrite per graded pick: about a minute
    ids=["export-deferred", "export-not-deferred"],
)
def test_pick_id_settlement_matches_full_read_settlement(tmp_path, deferred) -> None:
    new_output, new_state, _ = _run_slate(tmp_path / "new", legacy=False, deferred=deferred)
    old_output, old_state, _ = _run_slate(tmp_path / "old", legacy=True, deferred=deferred)

    graded = new_output["main"]["settled"] + new_output["flat"]["settled"]
    assert len(graded) >= 8, "the slate must grade picks or the comparison proves little"
    assert {entry["result"] for entry in graded} == {"win", "loss", "push"}
    assert (
        new_output["main"]["voided"] and new_output["main"]["still_open"] and new_output["main"]["failures"]
    )
    _compare("settlement output", new_output, old_output)
    for part in ("records", "mirror_chain", "audit", "exports", "model_ledgers"):
        _compare(part, new_state[part], old_state[part])
    # Rows the pass must leave alone: retired and settled rows, the unlisted sport, future games.
    states = {(r["ledger_tier"], r["pick_id"]): r["status"] for r in new_state["records"]}
    assert states[("main", "cricket-open")] == "open"
    assert states[("flat", "ncaab-old")] == "superseded"
    assert states[("main", "nba-future-0")] == "open"


@pytest.mark.slow
@pytest.mark.parametrize("size", ["small", "full"])
@pytest.mark.parametrize("deferred", [True, False], ids=["export-deferred", "export-not-deferred"])
def test_larger_slates_match(tmp_path, size, deferred) -> None:
    new_output, new_state, _ = _run_slate(tmp_path / "new", legacy=False, deferred=deferred, size=size)
    old_output, old_state, _ = _run_slate(tmp_path / "old", legacy=True, deferred=deferred, size=size)
    assert new_output["flat"]["voided"] and new_output["flat"]["still_open"]
    assert len(new_output["flat"]["settled"]) > 10
    _compare("settlement output", new_output, old_output)
    for part in ("records", "mirror_chain", "audit", "exports", "model_ledgers"):
        _compare(part, new_state[part], old_state[part])


@pytest.mark.slow
def test_second_pass_is_idempotent_and_identical(tmp_path) -> None:
    with pytest.MonkeyPatch.context() as patch:
        install_determinism(patch)
        slate = _slate(tmp_path, "tiny")
        with defer_sqlite_xlsx_exports():
            slate.settle_everything()
            after_first = slate.snapshot()
            second = slate.settle_everything()
        # Nothing graded twice: only the rows that were left open come back, and they stay open.
        assert second["main"]["settled"] == [] and second["flat"]["settled"] == []
        assert slate.snapshot()["records"] == after_first["records"]


# --------------------------------------------------------------------- the narrow path is taken


def _spy_on_reads(patch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    real = RuntimeLedgerStore.pick_rows

    def spy(self, **filters):
        rows = real(self, **filters)
        calls.append({"filters": filters, "rows": len(rows)})
        return rows

    patch.setattr(RuntimeLedgerStore, "pick_rows", spy)
    return calls


def test_settlement_reads_open_rows_and_single_picks_only(tmp_path) -> None:
    with pytest.MonkeyPatch.context() as patch:
        install_determinism(patch)
        slate = _slate(tmp_path, "tiny")
        flat_open_before = sum(
            1
            for row in slate.snapshot()["records"]
            if row["ledger_tier"] == "flat" and row["status"] == "open" and row["sport"] != "cricket"
        )
        calls = _spy_on_reads(patch)
        rows_calls: list[str] = []
        for owner in (MultiSportPickLedger, PickLedger):
            real_rows = owner.rows
            patch.setattr(
                owner,
                "rows",
                lambda self, *a, _real=real_rows, **k: (
                    rows_calls.append(type(self).__name__) or _real(self, *a, **k)
                ),
            )
        with defer_sqlite_xlsx_exports():
            output = slate.settle(slate.flat)
            settle_calls = list(calls)
        actions = len(output["settled"]) + len(output["voided"])
        assert actions > 5
        # The rebuild of the XLSX export on exit is the one full read left, once per ledger that changed.
        rebuild_calls = calls[len(settle_calls) :]
        assert [call["filters"].get("pick_id") for call in rebuild_calls] == [None]

        calls = settle_calls
        open_reads = [call for call in calls if call["filters"].get("status") == "open"]
        pick_reads = [call for call in calls if call["filters"].get("pick_id") is not None]
        assert len(open_reads) + len(pick_reads) == len(calls), "a read was neither open-only nor one pick"
        assert len(open_reads) == len(MAIN_LEDGER_SPORTS)  # one per allowlisted sport, never the unlisted one
        assert len(pick_reads) == actions
        assert all(call["rows"] == 1 for call in pick_reads)
        # Decoded rows: each open row once, plus one per graded pick. Never the settled or retired ones.
        assert sum(call["rows"] for call in open_reads) == flat_open_before
        # The router cache was filled by open_rows(), so no pick fell back to scanning every sport.
        assert rows_calls == []


def test_undeferred_settle_still_exports_every_row(tmp_path) -> None:
    ledger, store = _single_ledger(tmp_path)
    store_calls: list[dict[str, Any]] = []
    with pytest.MonkeyPatch.context() as patch:
        install_determinism(patch)
        store_calls = _spy_on_reads(patch)
        ledger.settle("p0", 101, 100)
    # Not deferred: the whole slice is read and written, as before.
    assert all(call["filters"].get("pick_id") is None for call in store_calls)
    exported = read_xlsx_rows(tmp_path / "picks.xlsx")[1]
    assert sorted(row["pick_id"] for row in exported) == ["p0", "p1", "p2"]
    assert {row["pick_id"]: row["status"] for row in exported} == {
        "p0": "settled",
        "p1": "open",
        "p2": "open",
    }
    store.close()


def test_deferral_ending_mid_settle_exports_every_row(tmp_path) -> None:
    """Pick-scoped read, then another thread's deferral context exits before the export write."""
    ledger, store = _single_ledger(tmp_path)
    with pytest.MonkeyPatch.context() as patch:
        install_determinism(patch)
        patch.setattr(ledger_module, "_sqlite_xlsx_export_deferred", lambda: True)
        patch.setattr(ledger_module, "_defer_sqlite_xlsx_export", lambda _ledger: False)
        calls = _spy_on_reads(patch)
        ledger.settle("p1", 90, 99)
        assert any(call["filters"].get("pick_id") == "p1" for call in calls)
        ledger.void("p2", "postponed")
    exported = read_xlsx_rows(tmp_path / "picks.xlsx")[1]
    assert {row["pick_id"]: row["status"] for row in exported} == {
        "p0": "open",
        "p1": "settled",
        "p2": "settled",
    }
    store.close()


def test_scoped_settle_marks_the_export_for_one_rebuild(tmp_path) -> None:
    ledger, store = _single_ledger(tmp_path)
    with pytest.MonkeyPatch.context() as patch:
        install_determinism(patch)
        with defer_sqlite_xlsx_exports():
            ledger.settle("p0", 101, 100)
            ledger.void("p1", "postponed")
            assert not (tmp_path / "picks.xlsx").exists()
    exported = read_xlsx_rows(tmp_path / "picks.xlsx")[1]
    assert {row["pick_id"]: row["status"] for row in exported} == {
        "p0": "settled",
        "p1": "settled",
        "p2": "open",
    }
    store.close()


def test_scoped_read_still_refuses_retired_and_foreign_picks(tmp_path) -> None:
    ledger, store = _single_ledger(tmp_path)
    other = PickLedger(
        tmp_path / "other.xlsx",
        tmp_path / "events.jsonl",
        tier="flat",
        mirror=store,
        authority="sqlite",
        sport="nba",
    )
    with pytest.MonkeyPatch.context() as patch:
        install_determinism(patch)
        retired = _slice_rows("main", "mlb", (GAMES[0],))[-3]  # the superseded row
        ledger._mirror_row(retired, "append", "op-retired")
        with defer_sqlite_xlsx_exports():
            for action in (
                lambda: ledger.settle(retired["pick_id"], 1, 2),
                lambda: ledger.void(retired["pick_id"], "x"),
                lambda: ledger.settle("p0-nowhere", 1, 2),
                lambda: other.settle("p0", 1, 2),  # same pick id, other tier and sport
                lambda: other.void("p0", "x"),
            ):
                with pytest.raises(KeyError, match="unknown pick id"):
                    action()
    states = {row["pick_id"]: row["status"] for row in ledger.rows()}
    assert states == {"p0": "open", "p1": "open", "p2": "open"}
    store.close()


def test_settle_and_void_errors_and_idempotence_match_the_full_read(tmp_path) -> None:
    def battery(path: Path, legacy: bool) -> list[Any]:
        with pytest.MonkeyPatch.context() as patch:
            install_determinism(patch)
            if legacy:
                install_legacy_reads(patch)
            ledger, store = _single_ledger(path)
            outcomes: list[Any] = []
            steps = [
                lambda: ledger.settle("p0", 101, 100),
                lambda: ledger.settle("p0", 101, 100),  # idempotent re-settlement
                lambda: ledger.settle("p0", 7, 9),  # same pick, other scores
                lambda: ledger.settle("p0", 7, 9, correction_reason="provider corrected the score"),
                lambda: ledger.settle("p1", -1, 2),
                lambda: ledger.void("p1", "postponed"),
                lambda: ledger.void("p1", "postponed"),
                lambda: ledger.void("p1", "other reason"),
                lambda: ledger.void("p1", "other reason", correction_reason="operator override"),
                lambda: ledger.void("p2", "  "),
                lambda: ledger.settle("missing", 1, 1),
            ]
            with defer_sqlite_xlsx_exports():
                for step in steps:
                    try:
                        outcomes.append(step())
                    except (KeyError, ValueError) as error:
                        outcomes.append((type(error).__name__, str(error)))
            conn = sqlite3.connect(RuntimePaths.for_test(path).ledgers_db)
            conn.row_factory = sqlite3.Row
            try:
                outcomes.append(
                    [
                        (r["event_type"], r["pick_id"], event_payload(conn, r), r["event_hash"])
                        for r in conn.execute("SELECT * FROM ledger_events ORDER BY sequence")
                    ]
                )
            finally:
                conn.close()
            outcomes.append(read_xlsx_rows(path / "picks.xlsx")[1])
            store.close()
            return outcomes

    assert battery(tmp_path / "new", legacy=False) == battery(tmp_path / "old", legacy=True)


# ------------------------------------------------------------------ open_rows itself


def _single_ledger(tmp_path: Path) -> tuple[PickLedger, RuntimeLedgerStore]:
    store = RuntimeLedgerStore(RuntimePaths.for_test(tmp_path))
    ledger = PickLedger(
        tmp_path / "picks.xlsx",
        tmp_path / "events.jsonl",
        tier="main",
        mirror=store,
        authority="sqlite",
        sport="nba",
    )
    game = GAMES[0]
    for number in range(3):
        row = _row(
            pick_id=f"p{number}",
            sport="nba",
            game=game,
            market="total",
            selection="over",
            line=game.total + number,
            model=f"model-{number}",
            created=CREATED_BASE,
        )
        ledger._mirror_row(row, "append", f"op-append-{number}")
    return ledger, store


def test_open_rows_is_rows_filtered_to_open_in_the_same_order(tmp_path) -> None:
    ledger, store = _single_ledger(tmp_path)
    game = GAMES[0]
    # created_at ties between a NULL and a NOT NULL event id, inserted NULL first: a full read yields
    # rowid order, and so must open_rows().
    blank = _row(
        pick_id="blank",
        sport="nba",
        game=GAMES[-1],
        market="total",
        selection="over",
        line=1.5,
        model="model-z",
        created=CREATED_BASE,
    )
    ledger._mirror_row(blank, "append", "op-blank")
    late = _row(
        pick_id="late",
        sport="nba",
        game=game,
        market="spread",
        selection="home",
        line=-1.5,
        model="model-y",
        created=CREATED_BASE,
    )
    ledger._mirror_row(late, "append", "op-late")
    settled = _row(
        pick_id="done",
        sport="nba",
        game=game,
        market="spread",
        selection="away",
        line=1.5,
        model="model-x",
        created=CREATED_BASE,
        status="settled",
    )
    ledger._mirror_row(settled, "append", "op-done")
    expected = [row for row in ledger.rows() if row["status"] == "open"]
    assert [row["pick_id"] for row in expected] == ["p0", "p1", "p2", "blank", "late"]
    assert ledger.open_rows() == expected
    store.close()


def test_open_rows_xlsx_authority_filters_the_workbook(tmp_path) -> None:
    ledger = PickLedger(tmp_path / "picks.xlsx", tmp_path / "events.jsonl")
    game = GAMES[0]
    for number, status in enumerate(("open", "settled", "open")):
        ledger._write_rows(
            [
                *ledger.rows(),
                _row(
                    pick_id=f"x{number}",
                    sport="nba",
                    game=game,
                    market="total",
                    selection="over",
                    line=1.5 + number,
                    model="m",
                    created=CREATED_BASE,
                    status=status,
                ),
            ]
        )
    assert [row["pick_id"] for row in ledger.open_rows()] == ["x0", "x2"]


def test_open_rows_of_a_retired_ledger_without_a_workbook_is_empty(tmp_path) -> None:
    _, store = _single_ledger(tmp_path)
    retired = PickLedger(
        tmp_path / "gone.xlsx",
        tmp_path / "events.jsonl",
        tier="main",
        mirror=store,
        authority="sqlite",
        sport="nba",
        retired=True,
    )
    assert retired.rows() == [] and retired.open_rows() == []
    store.close()


def test_settle_pass_accepts_a_ledger_that_only_has_rows() -> None:
    class RowsOnly:
        def __init__(self) -> None:
            self.asked = 0

        def rows(self) -> list[dict]:
            self.asked += 1
            return []

    only = RowsOnly()
    args = argparse.Namespace(all_unsettled=True, void_postponed=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settle_module, "MarketOddsSnapshotStore", lambda path: None)
        output = settle_module._settle_all_unsettled(
            args, {"project": {"ledger_path": "data/ledgers.db"}}, only, espn=_FakeESPN([])
        )
    assert only.asked == 1 and output["settled"] == []
