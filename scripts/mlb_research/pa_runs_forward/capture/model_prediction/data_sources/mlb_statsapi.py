from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import time
import urllib.parse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from model_prediction.filelock import lock_exclusive, unlock

_logger = logging.getLogger(__name__)

STATS_API_BASE = "https://statsapi.mlb.com/api"
# Most game feeds one catch-up run fetches. A normal 3-day window is under 70 games; the
# cap must stay well above one day's games or a catch-up could not advance.
SNAPSHOT_CATCH_UP_MAX_GAMES = 100
# A game whose feed fails on this many different capture days, in runs where another feed
# worked or it was the only failure, is given up on so it cannot hold the window open.
SNAPSHOT_FEED_FAILURE_DAYS = 5
# Behind every MLB venue's clock, so a start's date here is never after its official date.
_PACIFIC = ZoneInfo("America/Los_Angeles")
SNAPSHOT_SCHEMA_VERSION = "mlb-statsapi-game-v1"
_BATTING_FIELDS = (
    "plateAppearances",
    "atBats",
    "hits",
    "doubles",
    "triples",
    "homeRuns",
    "baseOnBalls",
    "intentionalWalks",
    "hitByPitch",
    "strikeOuts",
    "sacFlies",
    "totalBases",
    "runs",
    "rbi",
)
_PITCHING_FIELDS = (
    "inningsPitched",
    "earnedRuns",
    "runs",
    "hits",
    "homeRuns",
    "baseOnBalls",
    "hitByPitch",
    "strikeOuts",
    "battersFaced",
    "numberOfPitches",
    "strikes",
)


class SnapshotMarkerError(Exception):
    """The catch-up's progress file exists but cannot be read."""


@dataclass(frozen=True)
class SnapshotCollectionResult:
    scheduled: int
    written: int
    skipped: tuple[dict[str, str], ...]
    output_path: str


class MLBStatsAPIClient:
    """Read-only official MLB schedule/game-feed adapter."""

    def __init__(self, base_url: str = STATS_API_BASE, timeout: float = 12) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def schedule(
        self, start_date: str, end_date: str, *, require_dates: bool = False
    ) -> list[dict[str, Any]]:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
        games: dict[int, dict[str, Any]] = {}
        chunks: list[tuple[date, date]] = []
        cursor = start
        while cursor <= end:
            chunk_end = min(end, cursor + timedelta(days=6))
            chunks.append((cursor, chunk_end))
            cursor = chunk_end + timedelta(days=1)
        with ThreadPoolExecutor(max_workers=8) as pool:
            payloads = pool.map(
                lambda chunk: self._get_json(
                    f"{self.base_url}/v1/schedule",
                    {
                        "sportId": 1,
                        "startDate": chunk[0].isoformat(),
                        "endDate": chunk[1].isoformat(),
                    },
                ),
                chunks,
            )
            for payload in payloads:
                if require_dates and "dates" not in payload:
                    raise ValueError(f"MLB schedule response for {start_date}..{end_date} has no 'dates' key")
                for day in payload.get("dates", []):
                    for game in day.get("games", []):
                        games[int(game["gamePk"])] = game
        return sorted(games.values(), key=lambda game: (game["gameDate"], game["gamePk"]))

    def live_feed(self, game_pk: int | str) -> dict[str, Any]:
        return self._get_json(f"{self.base_url}/v1.1/game/{game_pk}/feed/live")

    def snapshot(self, game: dict[str, Any], *, snapshot_type: str) -> dict[str, Any]:
        game_pk = int(game["gamePk"])
        payload = self.live_feed(game_pk)
        return compact_game_snapshot(payload, snapshot_type=snapshot_type)

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return curl_get_json(url, params, timeout=self.timeout)


def curl_get_json(url: str, params: dict[str, Any] | None = None, *, timeout: float) -> dict[str, Any]:
    """GET a Stats API URL through curl: four attempts with 0.4/0.8/1.6 s backoff.

    The reply is read as UTF-8, not in the PC's locale: cp1252 garbles accented
    names and has no reading at all for some of their bytes.

    Shared by ``MLBStatsAPIClient`` and ``mlb_lineups.MLBLineupClient`` so both
    reason about retries and timeouts in one place.
    """
    last_error: Exception | None = None
    query = urllib.parse.urlencode(params or {})
    request_url = f"{url}?{query}" if query else url
    for attempt in range(4):
        try:
            completed = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--compressed",
                    "--max-time",
                    str(int(timeout)),
                    "--connect-timeout",
                    "5",
                    "--retry",
                    "1",
                    request_url,
                ],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            return json.loads(completed.stdout)
        except (subprocess.CalledProcessError, ValueError) as error:
            last_error = error
            if attempt < 3:
                time.sleep(0.4 * (2**attempt))
    raise RuntimeError(f"MLB Stats API request failed: {url}: {last_error}")


def collect_game_snapshots(
    client: MLBStatsAPIClient,
    start_date: str,
    end_date: str,
    output_path: str | Path,
    *,
    snapshot_type: str = "historical_reconstruction",
    workers: int = 12,
    progress_every: int = 50,
    checkpoint_every: int = 100,
) -> SnapshotCollectionResult:
    if snapshot_type not in {"historical_reconstruction", "forward_pregame"}:
        raise ValueError("snapshot_type must be historical_reconstruction or forward_pregame")
    games = client.schedule(start_date, end_date)
    games = [game for game in games if game.get("gameType") == "R"]
    if snapshot_type == "historical_reconstruction":
        games = [game for game in games if game.get("status", {}).get("abstractGameState") == "Final"]
    else:
        now = datetime.now(UTC)
        games = [game for game in games if _parse_utc(game["gameDate"]) > now]
    written, skipped = _fetch_and_store(
        client,
        games,
        output_path,
        snapshot_type=snapshot_type,
        workers=workers,
        progress_every=progress_every,
        checkpoint_every=checkpoint_every,
    )
    return SnapshotCollectionResult(
        scheduled=len(games),
        written=len(written),
        skipped=tuple(skipped),
        output_path=str(Path(output_path)),
    )


def _fetch_and_store(
    client: MLBStatsAPIClient,
    games: list[dict[str, Any]],
    output_path: str | Path,
    *,
    snapshot_type: str,
    workers: int,
    progress_every: int,
    checkpoint_every: int,
) -> tuple[set[int], list[dict[str, str]]]:
    """Fetch these schedule games and merge them into the store: captured game_pks and failures."""
    store = MLBGameSnapshotStore(output_path)
    snapshots: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    written: set[int] = set()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(client.snapshot, game, snapshot_type=snapshot_type): game for game in games}
        for index, future in enumerate(as_completed(futures), start=1):
            game = futures[future]
            try:
                snapshots.append(future.result())
                written.add(int(game["gamePk"]))
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
                skipped.append({"game_pk": str(game.get("gamePk", "unknown")), "reason": str(error)})
            if checkpoint_every and len(snapshots) >= checkpoint_every:
                store.merge(snapshots)
                snapshots.clear()
            if progress_every and (index % progress_every == 0 or index == len(futures)):
                print(
                    f"MLB snapshot progress {index}/{len(futures)} ok={len(written)} skipped={len(skipped)}",
                    flush=True,
                )

    if snapshots:
        store.merge(snapshots)
    return written, skipped


@dataclass
class _CaptureProgress:
    """What the catch-up keeps between runs, in a small file beside the snapshot store."""

    complete_through: date | None
    failures: dict[int, list[str]]  # game_pk -> the capture days its feed failed on
    dropped: set[int]


def _progress_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    return path.with_name(f"{path.stem}_complete_through.json")


def _read_progress(path: Path) -> _CaptureProgress:
    """The saved marker, or an empty one only when the file does not exist.

    A marker that is there but cannot be read (a brief file lock, a cut write) must stop the
    run: starting again from the newest box score skips older waiting games for good.
    """
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return _CaptureProgress(
            date.fromisoformat(saved["complete_through"]),
            {int(game_pk): list(days) for game_pk, days in saved["failures"].items()},
            {int(game_pk) for game_pk in saved["dropped"]},
        )
    except FileNotFoundError:
        return _CaptureProgress(None, {}, set())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SnapshotMarkerError(
            f"MLB snapshot marker {path} is there but unreadable, so nothing was captured or written. "
            "If it is still unreadable on the next run, repair it by hand: deleting it skips any older "
            "game still waiting"
        ) from error


def _write_progress(path: Path, progress: _CaptureProgress) -> None:
    if progress.complete_through is None:
        return
    saved = {
        "complete_through": progress.complete_through.isoformat(),
        "failures": progress.failures,
        "dropped": sorted(progress.dropped),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    temporary.replace(path)


def _captured_games(path: str | Path, not_after: date) -> tuple[set[int], set[int], date | None]:
    """One pass over the store: game_pks with a row, those without a box score, newest date.

    The newest date needs a box score, and ignores rows dated after ``not_after``:
    either could start the marker past games never captured.
    """
    path = Path(path)
    captured: set[int] = set()
    no_box_score: set[int] = set()
    newest: date | None = None
    if not path.exists():
        return captured, no_box_score, newest
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("snapshot_type") == "forward_pregame":
                continue
            captured.add(int(row["game_pk"]))
            if not (row["away"].get("pitcher_order") or row["home"].get("pitcher_order")):
                no_box_score.add(int(row["game_pk"]))
                continue
            played = _parse_utc(row["game_start_utc"]).astimezone(_PACIFIC).date()
            if played <= not_after and (newest is None or played > newest):
                newest = played
    return captured, no_box_score, newest


def _official_date(game: dict[str, Any]) -> date:
    return date.fromisoformat(game.get("officialDate") or game["gameDate"][:10])


def _is_final(game: dict[str, Any]) -> bool:
    return game.get("status", {}).get("abstractGameState") == "Final"


def catch_up_game_snapshots(
    client: MLBStatsAPIClient,
    end_date: str,
    output_path: str | Path,
    *,
    lookback_days: int = 3,
    max_games: int = SNAPSHOT_CATCH_UP_MAX_GAMES,
) -> SnapshotCollectionResult:
    """Capture finished games missing from the store, and refresh the last ``lookback_days``.

    A marker beside the store holds the date through which every finished game is
    captured. It only moves forward, and never past a game that is unplayed or still
    missing, so failed feeds and outages are fetched later. Missing games go newest
    first: the starter and bullpen features have no staleness check.
    """
    end = date.fromisoformat(end_date)
    recent = end - timedelta(days=lookback_days)
    progress_path = _progress_path(output_path)
    progress = _read_progress(progress_path)
    captured, no_box_score, newest = _captured_games(output_path, end)
    if progress.complete_through is None and newest is not None:
        # The day before: the newest captured date may itself be only part captured.
        progress.complete_through = newest - timedelta(days=1)
        # Saved before any fetch: fetching is newest first, so a run killed after the store
        # write would otherwise start the next marker above games it had not reached.
        _write_progress(progress_path, progress)
    start = recent
    if progress.complete_through is not None:
        start = min(start, progress.complete_through + timedelta(days=1))

    schedule = client.schedule(start.isoformat(), end_date, require_dates=True)
    season = [game for game in schedule if game.get("gameType") == "R"]
    # A row without a box score does not cover a game since played (a makeup under the same
    # game_pk). A postponed or cancelled entry never gets one, so its row still counts.
    captured -= {
        int(game["gamePk"])
        for game in season
        if int(game["gamePk"]) in no_box_score
        and _is_final(game)
        and not (game["status"].get("detailedState") or "").startswith(("Postponed", "Cancelled"))
    }
    finals = [
        game for game in reversed(season) if _is_final(game) and int(game["gamePk"]) not in progress.dropped
    ]
    missing = [game for game in finals if int(game["gamePk"]) not in captured]
    refresh = [game for game in finals if int(game["gamePk"]) in captured and _official_date(game) >= recent]
    if len(missing) > max_games:
        dates = sorted(_official_date(game) for game in missing[max_games:])
        _logger.warning(
            "MLB snapshot capture capped at %d games: %d games from %s through %s wait for a later run",
            max_games,
            len(dates),
            dates[0],
            dates[-1],
        )

    games = (missing + refresh)[:max_games]
    written, skipped = _fetch_and_store(
        client,
        games,
        output_path,
        snapshot_type="historical_reconstruction",
        workers=12,
        progress_every=0,
        # Each merge rewrites the whole store, so write it once.
        checkpoint_every=0,
    )
    captured |= written
    for game_pk in written:
        progress.failures.pop(game_pk, None)
    failed = {int(item["game_pk"]) for item in skipped}
    if failed:
        _logger.warning("MLB snapshot capture failed for game_pk %s", ", ".join(map(str, sorted(failed))))
    # Several feeds failing with none working is an outage, not evidence against any one game.
    # A lone failure still counts, or the last game left could never be given up on.
    countable = sorted(failed - captured) if written or len(failed) == 1 else []
    for game_pk in countable:
        days = sorted({*progress.failures.get(game_pk, []), end_date})
        if len(days) < SNAPSHOT_FEED_FAILURE_DAYS:
            progress.failures[game_pk] = days
            continue
        progress.failures.pop(game_pk, None)
        progress.dropped.add(game_pk)
        _logger.warning(
            "MLB snapshot capture gave up on game_pk %s: its feed failed on %d different days. "
            "It will not be fetched again",
            game_pk,
            len(days),
        )

    waiting = [
        _official_date(game)
        for game in season
        if not _is_final(game) or int(game["gamePk"]) not in captured | progress.dropped
    ]
    through = min(end, min(waiting) - timedelta(days=1)) if waiting else end
    if progress.complete_through is None or through > progress.complete_through:
        progress.complete_through = through
    # Written after the store, so a run killed in between only repeats work.
    _write_progress(progress_path, progress)
    return SnapshotCollectionResult(
        scheduled=len(games),
        written=len(written),
        skipped=tuple(skipped),
        output_path=str(Path(output_path)),
    )


class MLBGameSnapshotStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        return rows

    def merge(self, snapshots: Iterable[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            lock_exclusive(lock.fileno())
            try:
                existing = {int(row["game_pk"]): row for row in self.rows()}
                for snapshot in snapshots:
                    existing[int(snapshot["game_pk"])] = snapshot
                ordered = sorted(existing.values(), key=lambda row: (row["game_start_utc"], row["game_pk"]))
                temporary = self.path.with_suffix(self.path.suffix + ".tmp")
                with temporary.open("w", encoding="utf-8") as handle:
                    for row in ordered:
                        handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
                temporary.replace(self.path)
            finally:
                unlock(lock.fileno())


def compact_game_snapshot(payload: dict[str, Any], *, snapshot_type: str) -> dict[str, Any]:
    game_data = payload["gameData"]
    live_data = payload["liveData"]
    boxscore = live_data.get("boxscore", {})
    linescore = live_data.get("linescore", {})
    players = game_data.get("players", {})
    teams = game_data["teams"]
    probable = game_data.get("probablePitchers", {})
    raw_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    sides: dict[str, Any] = {}
    for side in ("away", "home"):
        team_box = boxscore.get("teams", {}).get(side, {})
        batting_order = [int(player_id) for player_id in team_box.get("battingOrder", [])]
        pitcher_order = [int(player_id) for player_id in team_box.get("pitchers", [])]
        compact_players = []
        for key, player_box in team_box.get("players", {}).items():
            player_id = int(str(key).removeprefix("ID"))
            identity = players.get(f"ID{player_id}", player_box)
            person = identity.get("person", player_box.get("person", {}))
            stats = player_box.get("stats", {})
            batting = _select_stats(stats.get("batting", {}), _BATTING_FIELDS)
            pitching = _select_stats(stats.get("pitching", {}), _PITCHING_FIELDS)
            if (
                not batting
                and not pitching
                and player_id not in batting_order
                and player_id not in pitcher_order
            ):
                continue
            compact_players.append(
                {
                    "player_id": player_id,
                    "name": person.get("fullName") or person.get("displayName") or "Unknown",
                    "bat_side": _code(identity.get("batSide")),
                    "pitch_hand": _code(identity.get("pitchHand")),
                    "batting_order": batting_order.index(player_id) + 1
                    if player_id in batting_order
                    else None,
                    "pitching_order": pitcher_order.index(player_id) + 1
                    if player_id in pitcher_order
                    else None,
                    "batting": batting,
                    "pitching": pitching,
                }
            )
        sides[side] = {
            "team_id": int(teams[side]["id"]),
            "team_name": teams[side]["name"],
            "probable_pitcher_id": _integer(probable.get(side, {}).get("id")),
            "probable_pitcher_name": probable.get(side, {}).get("fullName"),
            "batting_order": batting_order,
            "pitcher_order": pitcher_order,
            "players": sorted(compact_players, key=lambda row: row["player_id"]),
            "runs": _integer(linescore.get("teams", {}).get(side, {}).get("runs")),
        }

    # First-inning YRFI from linescore innings
    innings = linescore.get("innings", [])
    first_inning = innings[0] if innings else {}
    first_inning_runs_away = _integer(first_inning.get("away", {}).get("runs", 0))
    first_inning_runs_home = _integer(first_inning.get("home", {}).get("runs", 0))
    yrfi = 1 if (first_inning_runs_away or 0) + (first_inning_runs_home or 0) > 0 else 0

    weather = game_data.get("weather", {})
    officials = [
        {
            "name": item.get("official", {}).get("fullName"),
            "type": item.get("officialType"),
        }
        for item in boxscore.get("officials", [])
    ]
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "snapshot_type": snapshot_type,
        "observed_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "source": "MLB Stats API",
        "source_url": f"{STATS_API_BASE}/v1.1/game/{payload['gamePk']}/feed/live",
        "source_payload_hash": raw_hash,
        "game_pk": int(payload["gamePk"]),
        "game_start_utc": game_data["datetime"]["dateTime"],
        "status": game_data.get("status", {}).get("detailedState"),
        "venue_id": _integer(game_data.get("venue", {}).get("id")),
        "venue_name": game_data.get("venue", {}).get("name"),
        "weather": {
            "condition": weather.get("condition"),
            "temperature_f": _number(weather.get("temp")),
            "wind": weather.get("wind"),
        },
        "officials": officials,
        "away": sides["away"],
        "home": sides["home"],
        "first_inning_runs_away": first_inning_runs_away or 0,
        "first_inning_runs_home": first_inning_runs_home or 0,
        "yrfi": yrfi,
    }


def _select_stats(raw: dict[str, Any], fields: tuple[str, ...]) -> dict[str, float | str]:
    output: dict[str, float | str] = {}
    for field in fields:
        value = raw.get(field)
        if value in (None, "", "-.--", ".---"):
            continue
        if field == "inningsPitched":
            output[field] = str(value)
        else:
            parsed = _number(value)
            if parsed is not None:
                output[field] = parsed
    return output


def _code(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("code") or value.get("description")
    return str(value) if value else None


def _integer(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)
