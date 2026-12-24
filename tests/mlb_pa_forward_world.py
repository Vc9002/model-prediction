"""A made-up 2027 around the forward test's runner: a clock, box rows, a schedule and fake child processes."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zoneinfo import ZoneInfo

import mlb_pa_forward_synth as synth
import pytest

FORWARD = Path(__file__).resolve().parents[1] / "scripts" / "mlb_research" / "pa_runs_forward"
STATSAPI = FORWARD / "capture" / "model_prediction" / "data_sources" / "mlb_statsapi.py"
# The test's own modules are imported by bare name, as its processes import them.
MODULES = ("hashes", "mlb_log", "runner", "health", "read_forward", "run_forward")
EASTERN = ZoneInfo("America/New_York")
OPENING = date(2027, 4, 1)


def load(monkeypatch: pytest.MonkeyPatch):
    """The forward modules, fresh; `unload` removes them so no other test meets these names."""
    try:
        importlib.import_module("msvcrt")
    except ImportError:  # CI runs on Linux; only the lock needs it, and its tests are Windows-only
        monkeypatch.setitem(sys.modules, "msvcrt", ModuleType("msvcrt"))
    unload()
    monkeypatch.syspath_prepend(str(FORWARD))
    loaded = SimpleNamespace(**{name: importlib.import_module(name) for name in MODULES})
    assert Path(loaded.runner.__file__).parent == FORWARD
    return loaded


def unload() -> None:
    for name in MODULES:
        sys.modules.pop(name, None)


def capture_copy() -> ModuleType:
    spec = importlib.util.spec_from_file_location("forward_capture_statsapi", STATSAPI)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def at(day: date, hour: int = 9, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=EASTERN)


class Clock:
    """Moves on by a second at every reading, and by the wait at every sleep."""

    def __init__(self, start: datetime) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += timedelta(seconds=seconds)


def game(
    pk: int,
    day: date,
    home: int,
    away: int,
    *,
    hour: int = 19,
    state: str = "Scheduled",
    starters: tuple = (True, True),
    score: tuple | None = None,
    kind: str = "R",
    **status,
) -> dict:
    """One game as the schedule lists it."""
    abstract = "Final" if state in ("Final", "Postponed", "Cancelled") else "Preview"
    teams = {}
    for i, (side, team) in enumerate((("home", home), ("away", away))):
        teams[side] = {"team": {"id": team, "name": f"Club {team}"}}
        if starters[i]:
            teams[side]["probablePitcher"] = {"id": synth.starters(team)[0]}
        if score:
            teams[side]["score"] = score[i]
    return {
        "gamePk": pk,
        "gameType": kind,
        "officialDate": day.isoformat(),
        "gameDate": at(day, hour).astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": {"abstractGameState": abstract, "detailedState": state, **status},
        "venue": {"id": home + 1000},
        "teams": teams,
    }


def feed(row: dict) -> dict:
    """The live feed that a made-up box row would have come from."""
    sides = {}
    for side in ("home", "away"):
        box = row[side]
        sides[side] = {
            "battingOrder": box["batting_order"],
            "pitchers": box["pitcher_order"],
            "players": {
                f"ID{p['player_id']}": {
                    "person": {"id": p["player_id"], "fullName": "Made Up"},
                    "stats": {"batting": p["batting"], "pitching": p["pitching"]},
                }
                for p in box["players"]
            },
        }
    return {
        "gamePk": row["game_pk"],
        "gameData": {
            "datetime": {"dateTime": row["game_start_utc"]},
            "status": {"detailedState": row["status"]},
            "venue": {"id": row["venue_id"], "name": "Park"},
            "teams": {s: {"id": row[s]["team_id"], "name": "Club"} for s in ("home", "away")},
        },
        "liveData": {
            "boxscore": {"teams": sides},
            "linescore": {"teams": {s: {"runs": row[s]["runs"]} for s in ("home", "away")}},
        },
    }


def box_row(pk: int, day: date, home: int = 101, away: int = 102) -> dict:
    """A made-up finished game, in the design file's layout."""
    template = next(r for r in synth.rows() if r["home"]["team_id"] == home)
    other = next(r for r in synth.rows() if r["away"]["team_id"] == away)
    return {
        "game_pk": pk,
        "game_start_utc": f"{day.isoformat()}T23:05:00Z",
        "venue_id": home + 1000,
        "status": "Final",
        "home": template["home"],
        "away": other["away"],
    }


def forecast_values(number: int) -> dict:
    """Distinctive numbers, so a test can see that none of them is printed."""
    mean = 4.0 + number % 7 / 7 + 0.000123
    return {
        "home_mean": mean,
        "away_mean": 4.111111,
        "margin": mean - 4.111111,
        "total": mean + 4.111111,
        "win": 0.512345,
        "logit_win": 0.523456,
    }


VERSIONS = ("S", "P", "comparison_S", "comparison_P", "S_hit_avg", "S_pit_avg", "P_hit_avg", "P_pit_avg")


class World:
    """What the runner's two child processes would answer. Replies cross JSON, as the real ones do."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.copy = capture_copy()
        self.games: list[dict] = []
        self.boxes: dict[int, dict] = {}  # what the feed can serve
        self.broken: set[int] = set()  # feeds that fail
        self.schedule_fails = False
        self.forecast_fails = False
        self.requests: list[dict] = []
        self.histories: list[list[dict]] = []
        self.error: type[Exception] | None = None

    def capture(self, request: dict) -> dict:
        request = json.loads(json.dumps(request))
        self.requests.append(request)
        op = request["op"]
        if op == "boxscores":
            self._store(Path(request["store"]), request)
            return {"written": 0, "again_written": [], "again_failed": []}
        if op == "schedule":
            if self.schedule_fails:
                raise self.error("ValueError")
            inside = [
                g for g in self.games if request["start_date"] <= g["officialDate"] <= request["end_date"]
            ]
            reply = {"dates": [{"games": inside}]}
            return json.loads(
                json.dumps({"observed_at_utc": self.clock().isoformat(), "sha256": "x", "reply": reply})
            )
        inside = [g for g in self.games if request["start_date"] <= g["officialDate"] <= request["end_date"]]
        return json.loads(json.dumps({"observed_at_utc": self.clock().isoformat(), "games": inside}))

    def _store(self, path: Path, request: dict) -> None:
        """The catch-up gets the last three days; `again` gets the games asked for by id."""
        end = date.fromisoformat(request["end_date"])
        wanted = {
            pk
            for pk, row in self.boxes.items()
            if timedelta(0) < end - date.fromisoformat(row["game_start_utc"][:10]) <= timedelta(days=3)
        }
        wanted |= set(request["again"]) & set(self.boxes)
        rows = {}
        if path.exists():
            rows = {r["game_pk"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        for pk in sorted(wanted - self.broken):
            made = self.copy.compact_game_snapshot(feed(self.boxes[pk]), snapshot_type="made_up")
            made["observed_at_utc"] = self.clock().isoformat()
            rows[pk] = made
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")

    def forecaster(self, request: dict) -> dict:
        request = json.loads(json.dumps(request))
        lines = Path(request["history"]).read_text(encoding="utf-8").splitlines()
        self.histories.append([json.loads(line) for line in lines])
        if self.forecast_fails:
            raise self.error("LoaderError: made up")
        games, reasons = {}, {}
        for g in request["slate"]:
            named = g["home_starter"] is not None and g["away_starter"] is not None
            games[g["game_pk"]] = {
                name: forecast_values(g["game_pk"])
                for name in VERSIONS
                if named or not name.removeprefix("comparison_").startswith("P")
            }
            if not named:
                reasons[g["game_pk"]] = "STARTER_NOT_NAMED"
        return json.loads(json.dumps({"games": games, "reasons": reasons, "unusable": []}))


class Trial:
    """A started test in a temporary folder, run one morning at a time."""

    def __init__(self, forward: SimpleNamespace, folder: Path) -> None:
        self.f = forward
        self.root, self.copy = folder / "test", folder / "test_copy"
        self.data = folder / "design.jsonl"
        self.data.write_text("".join(json.dumps(r) + "\n" for r in synth.rows()), encoding="utf-8")
        self.clock = Clock(at(OPENING - timedelta(days=2), 12))
        self.world = World(self.clock)
        self.world.error = forward.runner.ChildFailed
        self.printed: list[str] = []
        forward.runner.start(self.root, self.data, self.copy, clock=self.clock)

    def morning(self, day: date, hour: int = 9, minute: int = 0, heads: Path | None = None) -> int:
        self.clock.now = at(day, hour, minute)
        return self.f.runner.morning(
            self.root,
            self.copy,
            clock=self.clock,
            sleep=self.clock.sleep,
            capture=self.world.capture,
            forecaster=self.world.forecaster,
            heads=heads,
            out=self.printed.append,
        )

    def records(self) -> list[dict]:
        return self.f.mlb_log.verify(self.root)

    def last_run(self) -> dict:
        return self.f.mlb_log.runs(self.records())[-1]["data"]

    def a_day(self, day: date, pk: int) -> None:
        """One game on `day` with its box score ready for the next morning."""
        self.world.games.append(game(pk, day, 101, 102))
        self.world.boxes[pk] = box_row(pk, day)

    def finish(self, day: date) -> None:
        for listed in self.world.games:
            if listed["officialDate"] < day.isoformat() and listed["status"]["detailedState"] == "Scheduled":
                listed["status"] = {"abstractGameState": "Final", "detailedState": "Final"}

    def clean_mornings(self, count: int, first: date = OPENING) -> date:
        """`count` mornings in a row with one game played each; returns the last one.

        The first lists nine put-off games as well, so that it is a full day.
        """
        for i in range(count):
            day = first + timedelta(days=i)
            self.a_day(day, 800000 + i)
            self.finish(day)
            put_off = [game(810000 + n, day, 103, 104, state="Postponed") for n in range(9 if i == 0 else 0)]
            self.world.games += put_off
            assert self.morning(day) == 0
            self.world.games = [g for g in self.world.games if g not in put_off]
        return first + timedelta(days=count - 1)
