"""quick-261127-inv-ncaaf-new-features, step 2: freeze the 2026 inputs and fetch the one missing CFBD payload.

``freeze``  OUTCOME-FREE. Freezes the 2026 ESPN summaries already held locally (no new ESPN scraping):
            the research crawl ``data/research/ncaaf_v7/raw/2026`` (fetched to 2026-11-21, the v7.1 walk's source)
            and the runtime live store ``<runtime>/research/ncaaf_v7/raw/2026`` (read-only; scheduled jobs write
            it). Rule: an event held in both uses the research-store file; a runtime-only event is used when its
            wrapper ``fetched_at_utc`` <= FREEZE_CUTOFF_UTC, and is COPIED into data/research/ncaaf_inv_261127/raw2026
            so later live writes cannot change the frozen set. Also freezes the runtime ESPN schedule (latest record
            per event observed <= the cutoff; ids, kickoff, neutral flag, game class, status and scores, the scores
            used only as admitted feature history). Writes outputs/.../raw2026_manifest.json (committed).
``cfbd``    One CFBD call: /games year 2026 seasonType both (venue id, neutral flag, conference-game flag,
            conferences, classification, week, the advance schedule). The key comes from the project .env and is
            never printed. The raw body is cached under data/research/ncaaf_inv_261127/cfbd (gitignored); everything
            downstream reads it through ``cfbd_games_2026`` which projects to the phase-1 non-score whitelist.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import inv_common as ic

nc = ic.nc
CFBD_FLOOR = 2300
CFBD_MAX_CALLS = 3
SCHEDULE_FREEZE = ic.DATA / "schedule2026.jsonl"
SCHEDULE_FIELDS = (
    "event_id",
    "season",
    "kickoff_utc",
    "home_id",
    "away_id",
    "neutral_site",
    "game_class",
    "status",
    "home_score",
    "away_score",
    "observed_at_utc",
)


def _wrapper_meta(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        w = json.load(fh)
    w.pop("body", None)
    return w


def cmd_freeze(_: argparse.Namespace) -> int:
    rt = ic.runtime_root()
    rt_raw = rt / "research" / "ncaaf_v7" / "raw" / "2026"
    cutoff = nc.parse_kickoff(ic.FREEZE_CUTOFF_UTC)
    research = {p.name.split(".")[0]: p for p in ic.RESEARCH_RAW_2026.glob("*.json.gz")}
    runtime = {p.name.split(".")[0]: p for p in rt_raw.glob("*.json.gz")}
    ic.RAW2026.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for eid in sorted(set(research) | set(runtime)):
        if eid in research:
            src, store = research[eid], "research"
        else:
            src, store = runtime[eid], "runtime"
        meta = _wrapper_meta(src)
        fetched = nc.parse_kickoff(meta.get("fetched_at_utc"))
        if store == "runtime" and (fetched is None or fetched > cutoff):
            counts["runtime_after_cutoff_skipped"] += 1
            continue
        if store == "runtime":
            dst = ic.RAW2026 / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            path = dst
        else:
            path = src
        counts[store] += 1
        counts["both_stores"] += int(eid in research and eid in runtime)
        files.append(
            {
                "event_id": eid,
                "store": store,
                "path": path.relative_to(ic.REPO).as_posix(),
                "file_sha256": nc.file_sha256(path),
                "body_sha256": meta.get("sha256"),
                "fetched_at_utc": meta.get("fetched_at_utc"),
                "start_utc": meta.get("start_utc"),
                "game_class": meta.get("game_class"),
            }
        )
    # schedule: latest record per event observed <= cutoff (ids / status / scores as history only)
    sched: dict[str, dict[str, Any]] = {}
    for r in ic.jsonl(rt / "research" / "ncaaf_v7" / "schedule.jsonl"):
        if r.get("season") != 2026:
            continue
        obs = nc.parse_kickoff(r.get("observed_at_utc"))
        if obs is None or obs > cutoff:
            continue
        prev = sched.get(str(r["event_id"]))
        if prev is None or str(r.get("observed_at_utc")) >= str(prev.get("observed_at_utc")):
            sched[str(r["event_id"])] = {k: r.get(k) for k in SCHEDULE_FIELDS}
    rows = sorted(sched.values(), key=lambda g: (str(g["kickoff_utc"]), str(g["event_id"])))
    nc.write_jsonl(SCHEDULE_FREEZE, rows)
    man = {
        "id": "ncaaf-inv-raw2026-manifest-261127",
        "frozen_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "freeze_cutoff_utc": ic.FREEZE_CUTOFF_UTC,
        "rule": "research-store file wins where both stores hold an event; runtime-only files fetched <= cutoff "
        "are copied into data/research/ncaaf_inv_261127/raw2026; nothing is fetched from ESPN",
        "counts": dict(counts),
        "files": files,
        "schedule": {
            "path": SCHEDULE_FREEZE.relative_to(ic.REPO).as_posix(),
            "sha256": nc.file_sha256(SCHEDULE_FREEZE),
            "events": len(rows),
            "status": dict(Counter(str(r.get("status")) for r in rows)),
        },
        "max_fetched_at_utc": max(str(f["fetched_at_utc"]) for f in files),
        "max_start_utc": max(str(f["start_utc"]) for f in files),
    }
    nc.write_json(ic.RAW2026_MANIFEST, man)
    print(json.dumps({k: man[k] for k in ("counts", "max_fetched_at_utc", "max_start_utc")}))
    print(json.dumps(man["schedule"]))
    return 0


GAMES_PARAMS = {"year": 2026, "seasonType": "both"}


def cmd_cfbd(_: argparse.Namespace) -> int:
    from model_prediction.data_sources.cfbd import CFBDClient
    from model_prediction.runtime_paths import load_dotenv_into_environ

    load_dotenv_into_environ(ic.REPO / ".env")
    client = CFBDClient(cache_root=ic.CFBD_CACHE, quota_floor=CFBD_FLOOR, max_calls=CFBD_MAX_CALLS)
    before = client.info().get("remainingCalls") if not client.is_cached("games", GAMES_PARAMS) else None
    rows = client.fetch("games", GAMES_PARAMS)
    meta = client.cached_meta("games", GAMES_PARAMS) or {}
    log = {
        "endpoint": "/games",
        "params": GAMES_PARAMS,
        "rows": len(rows),
        "calls_made_this_process": client.calls_made,
        "remaining_before": before,
        "remaining_after": client.remaining,
        "fetched_at_utc": meta.get("fetched_at_utc"),
        "body_sha256": meta.get("sha256"),
    }
    nc.write_json(ic.OUT / "cfbd_fetch_log.json", log)
    print(json.dumps(log))
    return 0


def cfbd_games_2026() -> list[dict[str, Any]]:
    """CFBD 2026 games projected to the phase-1 non-score whitelist at parse time."""
    from build_library import GAMES_WHITELIST

    folder = ic.CFBD_CACHE / "games"
    p = next(q for q in folder.glob("*.json") if not q.name.endswith(".meta.json"))
    return [{k: r.get(k) for k in GAMES_WHITELIST} for r in json.loads(p.read_text(encoding="utf-8"))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("cfbd")
    args = ap.parse_args()
    return {"freeze": cmd_freeze, "cfbd": cmd_cfbd}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
