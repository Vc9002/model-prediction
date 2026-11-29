"""Same-game starting lineups ("starters at tip") for NCAAB. Research only.

The starting five is fixed at tip, so a decision made AT tip may use it; it is later than the posted closing line and
is therefore TIP-TIME information, not pre-game information. ESPN shows the starter flags only once a game is live.

Two sources, one store (`starters_tip.jsonl`, key event|team|basis):
  * `build-local`: history from the player boxes already on disk (0 requests). Only ids, tip time and the starter flag
    are read; no score or box stat is stored. `observed_at_utc` is when that box file was written (after the game);
    `knowable_at_utc` is the tip time, because the flag does not change after tip.
  * `forward`: polls today's scoreboard and, for D1-vs-D1 games that are live, reads the summary's starter flags.
    The summary body is never stored (it holds scores); only ids, flags, status/clock and a hash are. `observed_at_utc`
    is the real fetch time, so the PIT test is "observed after tip", and minutes_after_tip says how late.

Usage (from the repo root):
    .venv/Scripts/python scripts/ncaab_research/data2_261128/d2_starters.py build-local
    .venv/Scripts/python scripts/ncaab_research/data2_261128/d2_starters.py forward
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

import d2_common as c

STORE = "starters_tip.jsonl"
BOX_ROOT = c.REPO / "data" / "research" / "ncaab_external" / "espn_player_boxes"
SEASONS = (
    2023,
    2024,
    2025,
    2026,
    2027,
)  # 2027 rows hold ids and flags only (no score is read); the usefulness read refuses 2027
N_STARTERS = 5


def _parse_iso_z(text: str) -> datetime:
    return datetime.strptime(text.replace("Z", "")[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=UTC)


def local_rows(path: Path) -> list[dict[str, Any]]:
    """Two rows (home, away) from one local box file. Reads ids, tip time and starter flags only."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not (d.get("event_id") and d.get("event_start_utc")) or d.get("season_year") not in SEASONS:
        return []
    rows: list[dict[str, Any]] = []
    sides = {s: d.get(s) or {} for s in ("home", "away")}
    ids_by_side = {
        s: sorted(
            str(p["athlete_id"]) for p in blk.get("players") or [] if p.get("starter") and p.get("athlete_id")
        )
        for s, blk in sides.items()
    }
    # ESPN sometimes copies one side's list onto the other: an athlete on both sides fails both (box-quality gate).
    overlap = bool(set(ids_by_side["home"]) & set(ids_by_side["away"]))
    for side, blk in sides.items():
        ids = ids_by_side[side]
        rows.append(
            {
                "event_id": str(d["event_id"]),
                "team_id": str(blk.get("team_id")),
                "side": side,
                "season_year": d.get("season_year"),
                "game_date_et": d.get("game_date"),
                "event_start_utc": d["event_start_utc"],
                "starters": ids,
                "n_starters": len(ids),
                "gate_ok": len(ids) == N_STARTERS and not overlap,
                "basis": "local_box",
                "source_path": f"{path.parent.name}/{path.name}",
                "knowable_at_utc": d["event_start_utc"],
                "box_observed_at_utc": d.get("observed_at_utc"),
            }
        )
    return rows


def cmd_build_local(args: argparse.Namespace) -> dict[str, Any]:
    store = c.JsonlStore(STORE)
    stats = {"files": 0, "rows_new": 0, "rows_dup": 0, "gate_fail": 0, "unreadable": 0}
    for day_dir in sorted(p for p in BOX_ROOT.iterdir() if p.is_dir() and p.name[:2] == "20"):
        for path in sorted(day_dir.glob("*.json")):
            stats["files"] += 1
            rows = local_rows(path)
            if not rows:
                stats["unreadable"] += 1
                continue
            for r in rows:
                if not r["gate_ok"]:
                    stats["gate_fail"] += 1
                new = store.append(f"{r['event_id']}|{r['team_id']}|local_box", r)
                stats["rows_new" if new else "rows_dup"] += 1
    c.JsonlStore(c.RUNS_FILE).append(
        f"d2_starters build-local|{c.utc_now_iso()}",
        {"command": "d2_starters build-local", "requests": 0, **stats},
    )
    return stats


def parse_live_summary(payload: Any) -> dict[str, Any] | None:
    """Starter flags and status from a live summary. Never reads or returns a score or a box stat."""
    if not isinstance(payload, dict):
        return None
    comp = ((payload.get("header") or {}).get("competitions") or [{}])[0]
    sides = {t.get("homeAway"): str((t.get("team") or {}).get("id")) for t in comp.get("competitors") or []}
    status_type = (comp.get("status") or {}).get("type") or {}
    if "home" not in sides or "away" not in sides or not comp.get("date"):
        return None
    starters: dict[str, list[str]] = {}
    for block in (payload.get("boxscore") or {}).get("players") or []:
        tid = str((block.get("team") or {}).get("id"))
        for stat in block.get("statistics") or []:
            for entry in stat.get("athletes") or []:
                aid = (entry.get("athlete") or {}).get("id")
                if aid is not None and entry.get("starter"):
                    starters.setdefault(tid, []).append(str(aid))
    return {
        "event_start_utc": comp["date"],
        "home_team_id": sides["home"],
        "away_team_id": sides["away"],
        "state": status_type.get("state"),
        "period": (comp.get("status") or {}).get("period"),
        "clock": (comp.get("status") or {}).get("displayClock"),
        "starters": {k: sorted(set(v)) for k, v in starters.items()},
    }


def _live_events(fetcher: c.Fetcher, date_et: str) -> list[dict[str, Any]]:
    data = fetcher.get_json(
        f"{c.SITE}/scoreboard", params={"dates": date_et.replace("-", ""), "groups": 50, "limit": 400}
    )
    out = []
    for ev in (data or {}).get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        teams = {t.get("homeAway"): str((t.get("team") or {}).get("id")) for t in comp.get("competitors", [])}
        out.append(
            {
                "event_id": str(ev.get("id")),
                "start_utc": ev.get("date"),
                "season_year": (ev.get("season") or {}).get("year"),
                "home": teams.get("home"),
                "away": teams.get("away"),
                "state": ((ev.get("status") or {}).get("type") or {}).get("state"),
            }
        )
    return out


def store_live(store: c.JsonlStore, ev: dict[str, Any], facts: dict[str, Any], url: str) -> int:
    """Write one row per team that has exactly five flagged starters. Returns rows written."""
    now = datetime.now(UTC)
    after = (now - _parse_iso_z(facts["event_start_utc"])).total_seconds() / 60.0
    written = 0
    for side, tid in (("home", facts["home_team_id"]), ("away", facts["away_team_id"])):
        ids = facts["starters"].get(tid, [])
        if len(ids) != N_STARTERS:
            c.log_skip(
                "starters_tip", f"{ev['event_id']}|{tid}", f"n_starters={len(ids)}", url, store.path.parent
            )
            continue
        rec = {
            "event_id": ev["event_id"],
            "team_id": tid,
            "side": side,
            "season_year": ev.get("season_year"),
            "event_start_utc": facts["event_start_utc"],
            "starters": ids,
            "n_starters": len(ids),
            "gate_ok": True,
            "basis": "live_poll",
            "source_url": url,
            "observed_at_utc": c.utc_now_iso(),
            "minutes_after_tip": round(after, 1),
            "period": facts["period"],
            "clock": facts["clock"],
            "knowable_at_utc": c.utc_now_iso(),
        }
        written += store.append(f"{ev['event_id']}|{tid}|live_poll", rec)
    return written


def cmd_forward(args: argparse.Namespace) -> dict[str, Any]:
    store = c.JsonlStore(STORE)
    fetcher = c.Fetcher(max_requests=args.max_requests, delay_s=args.delay)
    d1 = c.d1_team_ids()
    have = {k.rsplit("|", 2)[0] for k in store.key_set() if k.endswith("|live_poll")}
    now_et = datetime.now(UTC).astimezone(ZoneInfo("America/New_York"))
    # Today and yesterday (ET): a game that tipped late yesterday can still be live after midnight.
    dates = {str(now_et.date()), str((now_et - timedelta(days=1)).date())}
    stats = {"live_events": 0, "rows_written": 0, "skipped_known": 0}
    try:
        for day in sorted(dates):
            for ev in _live_events(fetcher, day):
                if ev["state"] != "in" or ev["home"] not in d1 or ev["away"] not in d1:
                    continue
                if ev["event_id"] in have:
                    stats["skipped_known"] += 1
                    continue
                stats["live_events"] += 1
                url = f"{c.SITE}/summary?event={ev['event_id']}"
                facts = parse_live_summary(fetcher.get_json(url))
                if facts is None:
                    c.log_skip("starters_tip", ev["event_id"], "no_summary", url, store.path.parent)
                    continue
                stats["rows_written"] += store_live(store, ev, facts, url)
    finally:
        c.log_run("d2_starters forward", fetcher, dict(stats), store.path.parent)
        fetcher.close()
    return {"requests": fetcher.requests, **stats}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-local")
    p = sub.add_parser("forward")
    p.add_argument("--max-requests", type=int, default=c.HARD_CAP_REQUESTS)
    p.add_argument("--delay", type=float, default=c.DEFAULT_DELAY_S)
    args = ap.parse_args(argv)
    out = cmd_build_local(args) if args.cmd == "build-local" else cmd_forward(args)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
