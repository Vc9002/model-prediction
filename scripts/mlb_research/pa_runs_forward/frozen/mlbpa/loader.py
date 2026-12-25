"""Both file layouts -> one layout, and the copy the served code is allowed to read.

The copy uses the design file's layout with the club id as the club's name and
the player id as the pitcher's, because the served code matches on names.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from . import env

EASTERN = ZoneInfo("America/New_York")
LAST_DESIGN_DATE = date(2026, 8, 6)
PLAYED_PREFIXES = ("Final", "Game Over", "Completed")
DESIGN_PLAYED_COUNTS = {2024: 2420, 2025: 2430, 2026: 1569}
MASK_SEED = 20261223
BATTING_KEYS = ("plateAppearances", "strikeOuts", "baseOnBalls", "hitByPitch", "homeRuns", "hits")
PITCHING_KEYS = ("battersFaced", "strikeOuts", "baseOnBalls", "hitByPitch", "homeRuns", "hits", "earnedRuns")


class SealedAccessError(RuntimeError):
    pass


class LoaderError(RuntimeError):
    """Messages carry a game id and a field name, never a value."""


@dataclass(frozen=True, slots=True)
class Batting:
    pa: int
    k: int
    bb: int
    hbp: int
    hr: int
    hits: int


@dataclass(frozen=True, slots=True)
class Pitching:
    ip: str
    bf: int
    k: int
    bb: int
    hbp: int
    hr: int
    hits: int
    er: int


@dataclass(frozen=True, slots=True)
class Player:
    pid: int
    batting: Batting | None
    pitching: Pitching | None


@dataclass(frozen=True, slots=True)
class Side:
    team: int
    runs: int
    pitcher_order: tuple[int, ...]
    batting_order: tuple[int, ...]
    players: tuple[Player, ...]

    @property
    def starter(self) -> int | None:
        return self.pitcher_order[0] if self.pitcher_order else None


@dataclass(frozen=True, slots=True)
class Game:
    pk: int
    season: int
    date: date  # the date the game is forecast on
    known: date  # ratings may use it from the day after this date
    start_utc: str
    venue: str
    innings: int
    status: str
    home: Side
    away: Side


def eastern_date(start_utc: str) -> date:
    return datetime.fromisoformat(start_utc.replace("Z", "+00:00")).astimezone(EASTERN).date()


def is_played(status: str) -> bool:
    return str(status).startswith(PLAYED_PREFIXES)


def _need(value: object, pk: object, field: str) -> object:
    if value is None or value == "":
        raise LoaderError(f"game {pk}: missing {field}")
    return value


def _line(stats: dict, keys: tuple[str, ...], pk: int, kind: str) -> list[int]:
    """The counts of a nonempty line. An absent or empty name stops the load; it is never 0."""
    return [int(float(_need(stats.get(key), pk, f"{kind}.{key}"))) for key in keys]


def _player(raw: dict, pk: int) -> Player:
    batting = raw.get("batting") or {}
    pitching = raw.get("pitching") or {}
    return Player(
        int(_need(raw.get("player_id"), pk, "player_id")),
        Batting(*_line(batting, BATTING_KEYS, pk, "batting")) if batting else None,
        Pitching(
            str(_need(pitching.get("inningsPitched"), pk, "pitching.inningsPitched")),
            *_line(pitching, PITCHING_KEYS, pk, "pitching"),
        )
        if pitching
        else None,
    )


def _side(pk: int, team: object, runs: object, pitchers: object, order: object, players: object) -> Side:
    side = Side(
        int(_need(team, pk, "team_id")),
        int(_need(runs, pk, "runs")),
        tuple(int(p) for p in _need(pitchers, pk, "pitcher_order")),
        tuple(int(p) for p in (order or ())),
        tuple(_player(p, pk) for p in _need(players, pk, "players")),
    )
    starter = next((p for p in side.players if p.pid == side.starter), None)
    if starter is None or starter.pitching is None:
        raise LoaderError(f"game {pk}: missing starter pitching line")
    return side


def _design_game(row: dict) -> Game:
    pk = int(row["game_pk"])
    start = str(row["game_start_utc"])
    day = eastern_date(start)
    # The loader's own copy carries these three; the raw design file does not.
    first = date.fromisoformat(row["official_date"]) if row.get("official_date") else day
    sides = {
        name: _side(
            pk,
            row[name].get("team_id"),
            row[name].get("runs"),
            row[name].get("pitcher_order"),
            row[name].get("batting_order"),
            row[name].get("players"),
        )
        for name in ("home", "away")
    }
    return Game(
        pk=pk,
        season=int(row.get("season") or day.year),
        date=first,
        known=max(day, first),
        start_utc=start,
        venue=str(_need(row.get("venue_id"), pk, "venue_id")),
        innings=int(row.get("scheduled_innings") or 9),
        status=str(row["status"]),
        **sides,
    )


def _sealed_game(row: dict) -> Game:
    pk = int(row["game_pk"])
    if row.get("parse_error"):
        raise LoaderError(f"game {pk}: parse_error")
    start = str(_need(row.get("start_utc"), pk, "start_utc"))
    first = date.fromisoformat(str(_need(row.get("official_date"), pk, "official_date")))
    sides = {
        name: _side(
            pk,
            row.get(f"{name}_team_id"),
            row.get(f"{name}_score"),
            row.get(f"{name}_pitcher_order"),
            row.get(f"{name}_batting_order"),
            row.get(f"{name}_players"),
        )
        for name in ("home", "away")
    }
    return Game(
        pk=pk,
        season=int(row["season"]),
        date=first,
        known=max(eastern_date(start), first),
        start_utc=start,
        venue=str(_need(row.get("venue_id"), pk, "venue_id")),
        innings=int(_need(row.get("scheduled_innings"), pk, "scheduled_innings")),
        status=str(row["status"]),
        **sides,
    )


def _rows(path: Path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _finish(games: list[Game], dropped: Counter) -> tuple[list[Game], Counter]:
    games.sort(key=lambda g: (g.date, g.start_utc, g.pk))
    if len({g.pk for g in games}) != len(games):
        raise LoaderError("duplicate game_pk")
    return games, dropped


def load_design(path: Path) -> tuple[list[Game], Counter]:
    """Played games through 2026-08-06, plus counts of dropped rows by (season, reason)."""
    games: list[Game] = []
    dropped: Counter = Counter()
    for row in _rows(path):
        # The date cut comes first, before any score field is looked at.
        day = eastern_date(str(row["game_start_utc"]))
        if day > LAST_DESIGN_DATE:
            continue
        if not is_played(row["status"]):
            dropped[(day.year, f"not played: {row['status']}")] += 1
            continue
        games.append(_design_game(row))
    return _finish(games, dropped)


def _is_sealed_data(path: Path) -> bool:
    return "history_fetch" in Path(path).resolve().as_posix().lower().split("/")


def _guard(path: Path, stage: str) -> None:
    """The real 2021-23 files open for `masked` and `read` alone."""
    if _is_sealed_data(path) and stage not in ("masked", "read"):
        raise SealedAccessError(f"stage {stage!r} may not open the 2021-23 data")


def sealed_sha256(path: Path, stage: str) -> str:
    _guard(path, stage)
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_sealed(path: Path, stage: str) -> tuple[list[Game], Counter]:
    """The only way into the 2021-23 layout."""
    _guard(path, stage)
    games: list[Game] = []
    dropped: Counter = Counter()
    for row in _rows(path):
        if not is_played(row.get("status", "")):
            dropped[(int(row["season"]), f"not played: {row.get('status')}")] += 1
            continue
        try:
            games.append(_sealed_game(row))
        except (KeyError, TypeError, ValueError) as error:
            # The message must not carry a value from a sealed row.
            raise LoaderError(f"game {row.get('game_pk')}: unreadable ({type(error).__name__})") from None
    return _finish(games, dropped)


def mask_scores(games: list[Game], design: list[Game]) -> list[Game]:
    """Step 7: both scores of every game become those of a random design game."""
    rng = random.Random(MASK_SEED)
    pool = [(g.home.runs, g.away.runs) for g in sorted(design, key=lambda g: g.pk)]
    out = []
    for game in sorted(games, key=lambda g: g.pk):
        home, away = pool[rng.randrange(len(pool))]
        out.append(replace(game, home=replace(game.home, runs=home), away=replace(game.away, runs=away)))
    return _finish(out, Counter())[0]


def check_design_counts(games: list[Game]) -> None:
    counts = dict(Counter(g.season for g in games))
    if counts != DESIGN_PLAYED_COUNTS:
        raise LoaderError(f"design games per season {counts} differ from the plan {DESIGN_PLAYED_COUNTS}")


def _copy_side(side: Side) -> dict:
    players = []
    for player in side.players:
        batting = player.batting
        pitching = player.pitching
        players.append(
            {
                "player_id": player.pid,
                "name": str(player.pid),
                "batting": dict(
                    zip(BATTING_KEYS, (getattr(batting, f) for f in Batting.__slots__), strict=True)
                )
                if batting
                else {},
                "pitching": {
                    "inningsPitched": pitching.ip,
                    **{
                        key: getattr(pitching, f)
                        for key, f in zip(PITCHING_KEYS, Pitching.__slots__[1:], strict=True)
                    },
                }
                if pitching
                else {},
            }
        )
    return {
        "team_id": side.team,
        "team_name": str(side.team),
        "runs": side.runs,
        "pitcher_order": list(side.pitcher_order),
        "batting_order": list(side.batting_order),
        "players": players,
    }


def write_copy(games: list[Game], path: Path) -> Path:
    """Write the served code's copy. Only ever inside this project's folder or a test's."""
    path = Path(path)
    if Path("E:/").resolve() in path.resolve().parents:
        raise LoaderError("the copy may not be written on E:")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The served starter index keeps a pickle beside its input; a stale one must not survive.
    path.with_suffix(".cache").unlink(missing_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for game in games:
            start = game.start_utc
            if game.known > eastern_date(start):
                # Known only from a date after its start's. The served cut-offs go by start
                # time, so the copy gives such a game a start on the date it becomes known.
                start = f"{game.known.isoformat()}T16:00:00Z"
            row = {
                "game_pk": game.pk,
                "season": game.season,
                "official_date": game.date.isoformat(),
                "game_start_utc": start,
                "venue_id": game.venue,
                "scheduled_innings": game.innings,
                "status": game.status,
                "home": _copy_side(game.home),
                "away": _copy_side(game.away),
            }
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    return path


def read_copy(path: Path) -> list[Game]:
    return _finish([_design_game(row) for row in _rows(path)], Counter())[0]


def load_design_cached(
    source: Path = env.DESIGN_SOURCE, out: Path = env.OUT
) -> tuple[list[Game], Counter, Path]:
    """Read E: once; afterwards read our own copy."""
    copy = out / "copy" / "design.jsonl"
    meta = out / "copy" / "design_dropped.json"
    stamp = [Path(source).stat().st_size, Path(source).stat().st_mtime_ns]
    if copy.exists() and meta.exists():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if saved["source_stamp"] == stamp:
            return read_copy(copy), Counter({(s, r): n for s, r, n in saved["dropped"]}), copy
    games, dropped = load_design(source)
    write_copy(games, copy)
    meta.write_text(
        json.dumps({"source_stamp": stamp, "dropped": [[s, r, n] for (s, r), n in dropped.items()]}),
        encoding="utf-8",
    )
    return games, dropped, copy
