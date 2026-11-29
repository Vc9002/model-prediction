"""ESPN pre-game predictor (BPI win probability and predicted margin) capture. Research only.

Endpoint: `<CORE>/events/{id}/competitions/{id}/predictor`. It answers for completed games too, with a `lastModified`
stamp. Whether the stored values stay frozen after the game is NOT assumed: `sample` records the lag from
`lastModified` to tip, `drift` re-fetches finished games and compares the prediction fields, and until a drift
check has run the history is "PIT-probable", not PIT-valid.

Stored per row (`predictor.jsonl`): event id, source URL, our `observed_at_utc`, ESPN `lastModified`, both team ids
(from the `$ref` urls), and a whitelist of prediction statistics per side. `rawgamescore` is outcome-derived and is
never stored. Re-running adds nothing: the key is event|lastModified|hash of the prediction fields.

Usage (from the repo root):
    .venv/Scripts/python scripts/ncaab_research/data2_261128/d2_predictor.py sample --per-season 40
    .venv/Scripts/python scripts/ncaab_research/data2_261128/d2_predictor.py backfill --seasons 2026 2025 --max-requests 4000
    .venv/Scripts/python scripts/ncaab_research/data2_261128/d2_predictor.py forward --days 3
    .venv/Scripts/python scripts/ncaab_research/data2_261128/d2_predictor.py drift --n 60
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

STORE = "predictor.jsonl"
DRIFT = "predictor_drift.jsonl"
# Whitelist: `rawgamescore` (outcome-derived) is deliberately absent.
STAT_WHITELIST = (
    "matchupquality",
    "teampredwinpct",
    "teampredmov",
    "opponentpredwinpct",
    "gameProjection",
    "teamChanceLoss",
)
FORBIDDEN_STATS = ("rawgamescore",)


def predictor_url(event_id: str) -> str:
    return f"{c.CORE}/events/{event_id}/competitions/{event_id}/predictor"


def _side(block: dict[str, Any]) -> tuple[str | None, dict[str, float | None], list[str]]:
    team_ref = (block.get("team") or {}).get("$ref")
    stats: dict[str, float | None] = {}
    other: list[str] = []
    for st in block.get("statistics") or []:
        name = st.get("name")
        if name in STAT_WHITELIST:
            val = st.get("value")
            stats[name] = float(val) if isinstance(val, int | float) else None
        elif name not in FORBIDDEN_STATS and name:
            other.append(str(name))
    return c.ref_id(team_ref, "teams"), stats, other


def parse_predictor(payload: Any) -> dict[str, Any] | None:
    """Prediction fields only; None when the payload lacks both sides (caller logs a skip)."""
    if not isinstance(payload, dict) or "homeTeam" not in payload or "awayTeam" not in payload:
        return None
    home_id, home_stats, other_h = _side(payload["homeTeam"])
    away_id, away_stats, other_a = _side(payload["awayTeam"])
    if not home_id or not away_id or not home_stats or not away_stats:
        return None
    return {
        "last_modified": payload.get("lastModified"),
        "name": payload.get("name"),
        "home_ref_team_id": home_id,
        "away_ref_team_id": away_id,
        "home": home_stats,
        "away": away_stats,
        "other_stat_names": sorted(set(other_h + other_a)),
    }


def row_key(event_id: str, parsed: dict[str, Any]) -> str:
    fields = {k: parsed[k] for k in ("last_modified", "home_ref_team_id", "away_ref_team_id", "home", "away")}
    return f"{event_id}|{parsed['last_modified']}|{c.sha256_json(fields)[:16]}"


def fetch_and_store(fetcher: c.Fetcher, store: c.JsonlStore, event_id: str, meta: dict[str, Any]) -> str:
    """Fetch one event. Returns 'stored', 'dup', or 'skip'."""
    url = predictor_url(event_id)
    payload = fetcher.get_json(url)
    if payload is None:
        c.log_skip("predictor", event_id, "no_payload", url, store.path.parent)
        return "skip"
    parsed = parse_predictor(payload)
    if parsed is None:
        c.log_skip("predictor", event_id, "unparsable_or_empty", url, store.path.parent)
        return "skip"
    rec = {
        "event_id": event_id,
        "source_url": url,
        "observed_at_utc": c.utc_now_iso(),
        "event_start_utc": meta.get("start_utc"),
        "season_year": meta.get("season_year"),
        "scoreboard_home_team_id": str(meta.get("home_team_id")),
        "scoreboard_away_team_id": str(meta.get("away_team_id")),
        **parsed,
    }
    return "stored" if store.append(row_key(event_id, parsed), rec) else "dup"


def _stored_event_ids(store: c.JsonlStore) -> set[str]:
    return {str(r["event_id"]) for r in store.iter_records()}


def select_backfill(seasons: list[int], done: set[str]) -> list[dict[str, Any]]:
    """Lined, completed D1-vs-D1 events for the seasons, newest first, minus those already stored."""
    lined = c.lined_event_ids()
    evs = [
        e
        for e in c.iter_event_index(set(seasons))
        if e["state"] == "post"
        and e["status_name"] == "STATUS_FINAL"
        and (
            e["season_year"] == 2027 or str(e["event_id"]) in lined
        )  # 2026-27: all D1 finals (coverage, no lines)
        and str(e["event_id"]) not in done
    ]
    evs.sort(key=lambda e: (e["season_year"], e["start_utc"], e["event_id"]), reverse=True)
    return evs


def cmd_sample(args: argparse.Namespace) -> dict[str, Any]:
    store = c.JsonlStore(STORE)
    fetcher = c.Fetcher(max_requests=args.max_requests, delay_s=args.delay)
    done = _stored_event_ids(store)
    lined = c.lined_event_ids()
    counts = {"stored": 0, "dup": 0, "skip": 0}
    try:
        for season in args.seasons:
            pool = [
                e
                for e in c.iter_event_index({season})
                if e["state"] == "post"
                and e["status_name"] == "STATUS_FINAL"
                and (season == 2027 or str(e["event_id"]) in lined)
                and str(e["event_id"]) not in done
            ]
            pool.sort(key=lambda e: (e["start_utc"], e["event_id"]))
            step = max(1, len(pool) // args.per_season)
            for ev in pool[::step][: args.per_season]:
                counts[fetch_and_store(fetcher, store, str(ev["event_id"]), ev)] += 1
    finally:
        c.log_run("d2_predictor sample", fetcher, {"counts": counts}, store.path.parent)
        fetcher.close()
    return {"requests": fetcher.requests, **counts}


def cmd_backfill(args: argparse.Namespace) -> dict[str, Any]:
    store = c.JsonlStore(STORE)
    fetcher = c.Fetcher(max_requests=args.max_requests, delay_s=args.delay)
    todo = select_backfill(args.seasons, _stored_event_ids(store))
    counts = {"stored": 0, "dup": 0, "skip": 0}
    exhausted = False
    try:
        for ev in todo:
            counts[fetch_and_store(fetcher, store, str(ev["event_id"]), ev)] += 1
    except c.BudgetExhausted:
        exhausted = True  # resumable: stored events are skipped on the next run
    finally:
        c.log_run(
            "d2_predictor backfill",
            fetcher,
            {"counts": counts, "todo": len(todo), "budget_exhausted": exhausted, "seasons": args.seasons},
            store.path.parent,
        )
        fetcher.close()
    return {"requests": fetcher.requests, "todo_at_start": len(todo), "budget_exhausted": exhausted, **counts}


def _scoreboard_events(fetcher: c.Fetcher, date_et: str) -> list[dict[str, Any]]:
    data = fetcher.get_json(
        f"{c.SITE}/scoreboard", params={"dates": date_et.replace("-", ""), "groups": 50, "limit": 400}
    )
    out: list[dict[str, Any]] = []
    for ev in (data or {}).get("events", []):
        comp = (ev.get("competitions") or [{}])[0]
        teams = {t.get("homeAway"): str((t.get("team") or {}).get("id")) for t in comp.get("competitors", [])}
        out.append(
            {
                "event_id": str(ev.get("id")),
                "start_utc": ev.get("date"),
                "season_year": (ev.get("season") or {}).get("year"),
                "home_team_id": teams.get("home"),
                "away_team_id": teams.get("away"),
                "state": ((ev.get("status") or {}).get("type") or {}).get("state"),
            }
        )
    return out


def cmd_forward(args: argparse.Namespace) -> dict[str, Any]:
    """Pre-game snapshot for today and the next days (scheduled D1-vs-D1 events only)."""
    store = c.JsonlStore(STORE)
    fetcher = c.Fetcher(max_requests=args.max_requests, delay_s=args.delay)
    d1 = c.d1_team_ids()
    today = datetime.now(UTC).astimezone(ZoneInfo("America/New_York")).date()
    counts = {"stored": 0, "dup": 0, "skip": 0}
    n_events = 0
    try:
        for k in range(args.days):
            for ev in _scoreboard_events(fetcher, str(today + timedelta(days=k))):
                if ev["state"] != "pre" or ev["home_team_id"] not in d1 or ev["away_team_id"] not in d1:
                    continue
                n_events += 1
                counts[fetch_and_store(fetcher, store, ev["event_id"], ev)] += 1
    finally:
        c.log_run("d2_predictor forward", fetcher, {"counts": counts, "events": n_events}, store.path.parent)
        fetcher.close()
    return {"requests": fetcher.requests, "events": n_events, **counts}


def cmd_drift(args: argparse.Namespace) -> dict[str, Any]:
    """Re-fetch finished games and compare prediction fields with what we stored (is the history frozen?)."""
    store = c.JsonlStore(STORE)
    drift = c.JsonlStore(DRIFT)
    fetcher = c.Fetcher(max_requests=args.max_requests, delay_s=args.delay)
    first: dict[str, dict[str, Any]] = {}
    for r in store.iter_records():
        if args.pregame_only and not (
            r.get("event_start_utc") and r["observed_at_utc"][:16] < r["event_start_utc"][:16]
        ):
            continue
        first.setdefault(str(r["event_id"]), r)
    ids = sorted(first)
    step = max(1, len(ids) // max(1, args.n))
    changed = same = 0
    try:
        for eid in ids[::step][: args.n]:
            old = first[eid]
            payload = fetcher.get_json(predictor_url(eid))
            new = parse_predictor(payload) if payload is not None else None
            if new is None:
                continue
            diff = [
                k
                for k in ("last_modified", "home", "away", "home_ref_team_id", "away_ref_team_id")
                if new[k] != old.get(k)
            ]
            now_iso = c.utc_now_iso()
            # The key carries the full timestamp: a date-only key silently dropped every later run of the same day
            # (2026-11-29: 55 changed forecasts counted but never stored). tip time and played flag let the
            # post-tip (frozen?) and pre-tip (daily refresh) groups be split without a join.
            drift.append(
                f"{eid}|{now_iso}",
                {
                    "event_id": eid,
                    "observed_at_utc": now_iso,
                    "event_start_utc": old.get("event_start_utc"),
                    "played_before_refetch": bool(
                        old.get("event_start_utc") and old["event_start_utc"][:16] < now_iso[:16]
                    ),
                    "stored_observed_at_utc": old.get("observed_at_utc"),
                    "changed_fields": diff,
                    "stored_last_modified": old.get("last_modified"),
                    "new_last_modified": new["last_modified"],
                    "stored_home_win": old["home"].get("teampredwinpct"),
                    "new_home_win": new["home"].get("teampredwinpct"),
                },
            )
            changed += bool(diff)
            same += not diff
    finally:
        c.log_run("d2_predictor drift", fetcher, {"changed": changed, "same": same}, store.path.parent)
        fetcher.close()
    return {"requests": fetcher.requests, "changed": changed, "unchanged": same}


FACTS_FILE = (
    c.MARKET_DIR / "new_261128" / "game_facts.jsonl"
)  # earlier capture: ids and tip times of 2026-27 finals


def cmd_backfill_facts(args: argparse.Namespace) -> dict[str, Any]:
    """2026-27 completed games the archived scoreboard misses (it stops mid-November): ids and tip times from the
    earlier capture's game_facts (only id, tip time, team ids and status are read; no score or box field)."""
    store = c.JsonlStore(STORE)
    fetcher = c.Fetcher(max_requests=args.max_requests, delay_s=args.delay)
    done = _stored_event_ids(store)
    d1 = c.d1_team_ids()
    todo: list[dict[str, Any]] = []
    with FACTS_FILE.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if (
                r.get("source") == "summary"
                and r.get("status") == "STATUS_FINAL"
                and str(r["event_id"]) not in done
                and str(r["home_team_id"]) in d1
                and str(r["away_team_id"]) in d1
            ):
                todo.append(
                    {
                        "event_id": str(r["event_id"]),
                        "start_utc": r["event_start_utc"],
                        "season_year": 2027,
                        "home_team_id": r["home_team_id"],
                        "away_team_id": r["away_team_id"],
                    }
                )
    counts = {"stored": 0, "dup": 0, "skip": 0}
    exhausted = False
    try:
        for ev in todo:
            counts[fetch_and_store(fetcher, store, ev["event_id"], ev)] += 1
    except c.BudgetExhausted:
        exhausted = True
    finally:
        c.log_run(
            "d2_predictor backfill-facts",
            fetcher,
            {"counts": counts, "todo": len(todo), "budget_exhausted": exhausted},
            store.path.parent,
        )
        fetcher.close()
    return {"requests": fetcher.requests, "todo_at_start": len(todo), "budget_exhausted": exhausted, **counts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sample", "backfill", "backfill-facts", "forward", "drift"):
        p = sub.add_parser(name)
        p.add_argument("--max-requests", type=int, default=c.HARD_CAP_REQUESTS)
        p.add_argument("--delay", type=float, default=c.DEFAULT_DELAY_S)
        if name in ("sample", "backfill"):
            p.add_argument(
                "--seasons", type=int, nargs="+", default=[2027, 2026, 2025] if name == "sample" else [2026]
            )
        if name == "sample":
            p.add_argument("--per-season", type=int, default=40)
        if name == "forward":
            p.add_argument("--days", type=int, default=3)
        if name == "drift":
            p.add_argument("--n", type=int, default=60)
            p.add_argument(
                "--pregame-only",
                action="store_true",
                help="only rows first observed before tip (re-fetched after the game: detects a post-game rewrite)",
            )
    args = ap.parse_args(argv)
    handlers = {
        "sample": cmd_sample,
        "backfill": cmd_backfill,
        "backfill-facts": cmd_backfill_facts,
        "forward": cmd_forward,
        "drift": cmd_drift,
    }
    out = handlers[args.cmd](args)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
