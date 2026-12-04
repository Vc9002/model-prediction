"""Counts-only status for the DRAFT J1 forward test (``outputs/ncaab/candidates_261204/DRAFT_PREREG_J1.md``).

Not registered. This tool reads six identity fields of each scoreboard event and never a score, a line, a
projection or a ledger row. No read-once scorer exists.

    python forward_status.py draft --data-root E:/MP          # rebuild j1_draft.json (2025-26 inputs only)
    python forward_status.py status --events FILE             # refuses until the spec carries a commit date
    python forward_status.py status --events FILE --rehearse-season 2026 --after 2025-12-08
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(HERE.parent / "feature_lab_261127") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "feature_lab_261127"))

import lab_common as lc

SPEC = HERE / "j1_draft.json"
D1_PRIOR_SEASON = 2026
D1_MIN_GAMES = 8
SEASON = 2027
MIN_GAMES, MIN_DATES = 3400, 60
READ_NOT_BEFORE = "2027-04-15"
PINNED_FILES = (
    "scripts/ncaab_research/candidates_261204/j1_frozen.json",
    "scripts/ncaab_research/candidates_261204/metrics.py",
    "scripts/ncaab_research/feature_lab_261127/rule_feature_lab_261127.json",
    "scripts/ncaab_research/feature_lab_261127/evaluate.py",
    "scripts/ncaab_research/feature_lab_261127/build_library.py",
    "scripts/ncaab_research/feature_lab_261127/lab_common.py",
    "scripts/ncaab_research/forward_261127/forward.py",
    "scripts/ncaab_research/player_features_261121.py",
    "src/model_prediction/models/ncaab_v7_serving.py",
    "src/model_prediction/models/ncaab_spread_v6.py",
    "config/models/ncaab-spread-v6.json",
    "outputs/ncaab/ncaab_v7_multiseason_frozen.json",
    "data/archive/ncaab_v7_prior_seasons.jsonl.gz",
)


def sha_file(path: Path) -> str:
    """sha256 with line endings normalised for text files, so a CRLF checkout does not read as drift."""
    data = path.read_bytes()
    if path.suffix != ".gz":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def drifted(files: Mapping[str, str], repo: Path = REPO) -> list[str]:
    return sorted(
        rel for rel, want in files.items() if not (repo / rel).is_file() or sha_file(repo / rel) != want
    )


def iter_events(path: Path, *, allow_locked: bool) -> Iterable[Mapping[str, Any]]:
    """Events of a research-format scoreboard file. A rehearsal drops locked days before parsing events."""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            day = rec.get("date")
            if day is None or rec.get("http_status") != 200:
                continue
            iso = f"{day[:4]}-{day[4:6]}-{day[6:8]}" if len(str(day)) == 8 else str(day)[:10]
            if not allow_locked and lc.is_locked(None, iso):
                continue
            yield from rec.get("events") or []


def d1_teams(events: Iterable[Mapping[str, Any]], season: int) -> list[str]:
    seen: set[str] = set()
    games: Counter[str] = Counter()
    for e in events:
        if e["season_year"] != season or not e["completed"] or str(e["event_id"]) in seen:
            continue
        seen.add(str(e["event_id"]))
        games.update((str(e["home_team_id"]), str(e["away_team_id"])))
    return sorted(t for t, n in games.items() if n >= D1_MIN_GAMES)


def count_eligible(
    events: Iterable[Mapping[str, Any]], d1: set[str], season: int, after: str
) -> dict[str, Any]:
    """Completed Division I games of ``season`` on Eastern days strictly after ``after``. Counts only."""
    done: dict[str, str] = {}
    open_ids: set[str] = set()
    for e in events:
        if e["season_year"] != season or not e["start_utc"]:
            continue
        if str(e["home_team_id"]) not in d1 or str(e["away_team_id"]) not in d1:
            continue
        day = lc.et_day(e["start_utc"])
        if day <= after:
            continue
        eid = str(e["event_id"])
        if e["completed"]:
            done[eid] = day
        else:
            open_ids.add(eid)
    dates = set(done.values())
    return {
        "completed_games": len(done),
        "game_dates": len(dates),
        "first_date": min(dates) if dates else None,
        "last_date": max(dates) if dates else None,
        "listed_not_completed": len(open_ids - set(done)),
        "minimum_reached": len(done) >= MIN_GAMES and len(dates) >= MIN_DATES,
    }


def build_draft(data_root: Path) -> dict[str, Any]:
    board = data_root / "data" / "research" / "ncaab_market" / "scoreboard.jsonl"
    frozen = json.loads((HERE / "j1_frozen.json").read_text(encoding="utf-8"))
    return {
        "status": "DRAFT_NOT_REGISTERED",
        "needs": "the operator's yes",
        "registered_after_date": None,
        "season": SEASON,
        "read_not_before": READ_NOT_BEFORE,
        "min_games": MIN_GAMES,
        "min_dates": MIN_DATES,
        "library_sha256": frozen["library_sha256"],
        "files_sha256": {rel: sha_file(REPO / rel) for rel in PINNED_FILES},
        "d1_rule": f"teams with at least {D1_MIN_GAMES} completed scoreboard games in {D1_PRIOR_SEASON - 1}-"
        f"{str(D1_PRIOR_SEASON)[2:]}",
        "d1_team_ids": d1_teams(iter_events(board, allow_locked=False), D1_PRIOR_SEASON),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--data-root", required=True, type=Path)
    s = sub.add_parser("status")
    s.add_argument("--events", required=True, type=Path)
    s.add_argument("--rehearse-season", type=int)
    s.add_argument("--after")
    args = ap.parse_args(argv)
    if args.cmd == "draft":
        SPEC.write_text(json.dumps(build_draft(args.data_root), indent=1) + "\n", encoding="utf-8")
        print("wrote", SPEC)
        return 0
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    rehearsal = args.rehearse_season is not None
    if rehearsal:
        if args.rehearse_season >= lc.LOCK_SEASON_MIN or not args.after:
            print("REFUSED: a rehearsal needs --after and a season before 2026-27", file=sys.stderr)
            return 2
        season, after = args.rehearse_season, args.after
    else:
        season, after = spec["season"], spec["registered_after_date"]
        if args.after or after is None:
            print("REFUSED: the draft is not registered; no forward window exists", file=sys.stderr)
            return 2
    out = count_eligible(
        iter_events(args.events, allow_locked=not rehearsal), set(spec["d1_team_ids"]), season, after
    )
    out.update(
        status=spec["status"],
        rehearsal=rehearsal,
        season=season,
        after=after,
        read_not_before=spec["read_not_before"],
        drifted_files=drifted(spec["files_sha256"]),
    )
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
