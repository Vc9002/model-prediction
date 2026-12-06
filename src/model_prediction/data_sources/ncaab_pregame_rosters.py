"""First-seen ESPN roster snapshots for teams with an upcoming NCAAB game.

These are research inputs. A historical roster fetched today remains a today-observed
record and must never be treated as a pregame observation for an earlier game.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from ..domain import parse_utc, utc_now
from .espn import ESPNClient
from .ncaab_boxscores import _write_first_seen


def capture_pregame_rosters(
    data_root: str | Path,
    game_date: str,
    client: ESPNClient | None = None,
    *,
    clock: Callable[[], datetime] = utc_now,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Capture each board team's roster only while its game is still pre-tip."""
    if max_workers < 1:
        raise ValueError("max_workers_must_be_positive")
    espn = client or ESPNClient()
    try:
        board = espn.scoreboard("NCAAB", game_date)
        now = clock()
        teams: dict[str, datetime] = {}
        for event in board.get("events") or []:
            try:
                competition = event["competitions"][0]
                state = (competition.get("status") or event.get("status") or {})["type"]["state"]
                tip = parse_utc(str(event["date"]))
                competitors = competition["competitors"]
                ids = [str(row["team"]["id"]) for row in competitors]
                if len(ids) != 2 or len(set(ids)) != 2:
                    continue
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            if state != "pre" or tip <= now:
                continue
            for team_id in ids:
                teams[team_id] = min(tip, teams.get(team_id, tip))

        season = int(game_date[:4]) + (int(game_date[5:7]) >= 7)
        root = Path(data_root) / "features" / "ncaab" / "pregame_rosters" / game_date

        def capture_one(item: tuple[str, datetime]) -> tuple[str, str]:
            team_id, tip = item
            path = root / f"{team_id}.json"
            if path.exists():
                return team_id, "existing"
            try:
                payload = espn.roster("NCAAB", team_id, season)
                observed = clock()
                if observed >= tip:
                    return team_id, "tipped_during_fetch"
                if str((payload.get("team") or {}).get("id")) != team_id:
                    return team_id, "team_id_mismatch"
                if not isinstance(payload.get("athletes"), list) or not payload["athletes"]:
                    return team_id, "empty_roster"
                digest = hashlib.sha256(
                    json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                record = {
                    "schema": "ncaab-pregame-roster-v1",
                    "team_id": team_id,
                    "game_date": game_date,
                    "season": season,
                    "observed_at_utc": observed.isoformat(),
                    "earliest_event_start_utc": tip.isoformat(),
                    "source": "espn:NCAAB:roster",
                    "source_sha256": digest,
                    "payload": payload,
                }
                return team_id, "captured" if _write_first_seen(path, record) else "existing"
            except httpx.HTTPStatusError as exc:
                return team_id, f"http_{exc.response.status_code}"
            except (OSError, TypeError, ValueError, httpx.HTTPError) as exc:
                return team_id, f"error:{type(exc).__name__}"

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            outcomes = list(pool.map(capture_one, sorted(teams.items())))
        return {
            "date": game_date,
            "eligible_teams": len(teams),
            "captured": sum(status == "captured" for _, status in outcomes),
            "existing": sum(status == "existing" for _, status in outcomes),
            "missing": [
                {"team_id": team_id, "reason": status}
                for team_id, status in outcomes
                if status not in {"captured", "existing"}
            ],
            "path": str(root),
        }
    finally:
        if client is None:
            espn.client.close()
