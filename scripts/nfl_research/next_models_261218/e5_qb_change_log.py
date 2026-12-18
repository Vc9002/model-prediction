"""E5: dated log of NFL quarterback changes known at decision time (research, accumulate only).

For every 2026 NFL game and each team, at two decision times (kickoff - 24 h and kickoff - 1 h) the log
records what was knowable then, from archives the daily run already writes with their capture times:

- projected QB1: the nflverse depth chart inside the latest efficiency snapshot captured at or before the
  decision time, rows with `dt` at or before it (as `nfl_efficiency_snapshot._qb1_rows` does live);
- last starter: the team's QB with the most pass attempts in its latest game before this one, from the
  same snapshot's `qb.parquet` (so a game whose stats were not yet published is not used);
- injury status of both players: the latest ESPN injury snapshot captured at or before the decision time
  (ignored if older than 48 h);
- `qb_change`: projected QB1 differs from the last starter.

The game list and kickoff times come from the newest snapshot's nflverse schedule; its scores, lines and
post-game QB columns are never read. No outcome or market line is read anywhere. Games before the first
efficiency snapshot (2026-10-27) are logged with status `no_snapshot`.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

REPO = Path(__file__).resolve().parents[3]
SNAPS = REPO / "data" / "processed" / "nfl" / "efficiency_snapshots"
INJURIES = REPO / "data" / "availability" / "nfl" / "espn_injury_snapshots"
OUT = REPO / "outputs" / "nfl_research" / "next_models_261218"
SEASON = 2026
HORIZONS = {"T-24h": timedelta(hours=24), "T-1h": timedelta(hours=1)}
INJURY_MAX_AGE = timedelta(hours=48)
EASTERN = ZoneInfo("America/New_York")
_SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm(name: str | None) -> str | None:
    if not name:
        return None
    text = re.sub(r"[^a-z ]", "", name.lower().replace("-", " "))
    return " ".join(_SUFFIX.sub("", text).split()) or None


def _snapshot_times() -> list[tuple[datetime, Path]]:
    out = []
    for path in SNAPS.iterdir():
        manifest = path / "manifest.json"
        if path.name.startswith(".") or not manifest.exists():
            continue
        observed = json.loads(manifest.read_text(encoding="utf-8"))["observed_at_utc"]
        out.append((datetime.fromisoformat(observed), path))
    return sorted(out)


def _injury_times() -> list[tuple[datetime, Path]]:
    out = []
    for path in INJURIES.glob("*/nfl-injuries-*.json"):
        stamp = path.name.split("-")[2]  # e.g. 20261214T000234+0000
        out.append((datetime.strptime(stamp, "%Y%m%dT%H%M%S%z"), path))
    return sorted(out)


def _latest_before(items: list[tuple[datetime, Path]], cutoff: datetime) -> tuple[datetime, Path] | None:
    chosen = None
    for observed, path in items:
        if observed > cutoff:
            break
        chosen = (observed, path)
    return chosen


class SnapshotCache:
    def __init__(self) -> None:
        self._depth: dict[Path, pl.DataFrame] = {}
        self._qb: dict[Path, pl.DataFrame] = {}
        self._inj: dict[Path, dict[str, dict[str, str]]] = {}

    def depth_qbs(self, snap: Path) -> pl.DataFrame:
        if snap not in self._depth:
            self._depth[snap] = (
                pl.read_parquet(
                    snap / "depth.parquet", columns=["dt", "team", "player_name", "pos_abb", "pos_rank"]
                )
                .filter((pl.col("pos_abb") == "QB") & (pl.col("pos_rank") == 1))
                .select("dt", "team", "player_name")
            )
        return self._depth[snap]

    def qb_games(self, snap: Path) -> pl.DataFrame:
        if snap not in self._qb:
            self._qb[snap] = pl.read_parquet(
                snap / "qb.parquet", columns=["game_id", "gameday", "team", "player_display_name", "attempts"]
            )
        return self._qb[snap]

    def injuries(self, path: Path) -> dict[str, dict[str, str]]:
        """Normalised QB name -> entry, QBs only."""
        if path not in self._inj:
            data = json.loads(path.read_text(encoding="utf-8"))
            self._inj[path] = {
                str(norm(e.get("player_name"))): e
                for e in data.get("entries", [])
                if e.get("position") == "QB"
            }
        return self._inj[path]


def kickoff_utc(gameday: str, gametime: str) -> datetime:
    local = datetime.strptime(f"{gameday} {gametime}", "%Y-%m-%d %H:%M").replace(tzinfo=EASTERN)
    return local.astimezone(UTC)


def team_row(
    cache: SnapshotCache,
    snaps: list[tuple[datetime, Path]],
    injuries: list[tuple[datetime, Path]],
    game: dict[str, object],
    team: str,
    horizon: str,
    decision: datetime,
) -> dict[str, object]:
    row: dict[str, object] = {
        "game_id": game["game_id"],
        "week": game["week"],
        "kickoff_utc": game["kickoff_utc"],
        "team": team,
        "horizon": horizon,
        "decision_utc": decision.isoformat(),
    }
    picked = _latest_before(snaps, decision)
    if picked is None:
        return row | {"status": "no_snapshot"}
    snap_time, snap = picked
    row["snapshot_utc"] = snap_time.isoformat()
    cutoff = decision.strftime("%Y-%m-%dT%H:%M:%SZ")
    depth = cache.depth_qbs(snap).filter((pl.col("team") == team) & (pl.col("dt") <= cutoff)).sort("dt")
    if depth.height:
        row["projected_qb1"] = depth["player_name"][-1]
        row["qb1_dt"] = depth["dt"][-1]
    kick_date = str(game["gameday"])
    played = cache.qb_games(snap).filter((pl.col("team") == team) & (pl.col("gameday") < kick_date))
    if played.height:
        last_id = played.sort("gameday")["game_id"][-1]
        last = played.filter(pl.col("game_id") == last_id).sort("attempts", descending=True)
        row["last_game_id"] = last_id
        row["last_starter"] = last["player_display_name"][0]
    inj = _latest_before(injuries, decision)
    if inj is not None and decision - inj[0] <= INJURY_MAX_AGE:
        entries = cache.injuries(inj[1])
        row["injury_snapshot_utc"] = inj[0].isoformat()
        for key in ("projected_qb1", "last_starter"):
            # Matched on name only: ESPN and nflverse team codes differ (LAR/LA, WSH/WAS) and two
            # listed QBs sharing a normalised name has not occurred.
            entry = entries.get(str(norm(row.get(key))))  # type: ignore[arg-type]
            row[f"{key}_injury_status"] = entry.get("status") if entry else None
    proj, last_starter = norm(row.get("projected_qb1")), norm(row.get("last_starter"))  # type: ignore[arg-type]
    if proj is None or last_starter is None:
        row["status"] = "incomplete"
        row["qb_change"] = None
    else:
        row["status"] = "ok"
        row["qb_change"] = proj != last_starter
    return row


def main() -> None:
    now = datetime.now(UTC)
    snaps = _snapshot_times()
    injuries = _injury_times()
    schedule = pl.read_parquet(snaps[-1][1] / "schedule.parquet").filter(pl.col("season") == SEASON)
    cache = SnapshotCache()
    rows = []
    for g in schedule.select("game_id", "week", "gameday", "gametime", "home_team", "away_team").to_dicts():
        if not g["gametime"]:
            continue
        kick = kickoff_utc(g["gameday"], g["gametime"])
        g["kickoff_utc"] = kick.isoformat()
        for horizon, lead in HORIZONS.items():
            decision = kick - lead
            if decision > now:
                continue  # not yet knowable; the next run picks it up
            for team in (g["home_team"], g["away_team"]):
                rows.append(team_row(cache, snaps, injuries, g, team, horizon, decision))
    frame = pl.DataFrame(rows, infer_schema_length=None)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.write_csv(OUT / "e5_qb_change_log.csv")
    ok = frame.filter(pl.col("status") == "ok")
    changes = ok.filter(pl.col("qb_change"))
    lines = [
        "# E5: NFL quarterback-change log (decision-time knowledge only)",
        "",
        f"Generated {now.isoformat()} from {len(snaps)} efficiency snapshots and {len(injuries)} injury snapshots.",
        f"Rows: {frame.height}; status counts: {dict(frame.group_by('status').len().iter_rows())}.",
        f"QB changes flagged (status ok): {changes.height} of {ok.height} team-horizon rows.",
        "",
        "| Kickoff (UTC) | Team | Horizon | Last starter | Projected QB1 | QB1 injury | Last starter injury |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in changes.sort("kickoff_utc").iter_rows(named=True):
        lines.append(
            f"| {r['kickoff_utc'][:16]} | {r['team']} | {r['horizon']} | {r['last_starter']} | {r['projected_qb1']} | "
            f"{r.get('projected_qb1_injury_status') or ''} | {r.get('last_starter_injury_status') or ''} |"
        )
    (OUT / "e5_qb_change_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
