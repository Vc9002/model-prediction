"""Counts-only status for the DRAFT J1 forward test (``outputs/ncaab/candidates_261204/DRAFT_PREREG_J1.md``).

Not registered. This tool reads identity fields of each scoreboard event and, for completion, either its
completed flag or the NAMES of local team-box files (never opened). It reads no score, line, projection or
ledger row. Its counts are an upper bound: the content checks on a final (status, points, home and away
ids) belong to the scorer, and no read-once scorer exists.

The 2026-27 feed: the schedule file ``pm_gap_261127/espn_extend.py scoreboard`` writes
(``data/research/ncaab_market/pm_gap_261127/scoreboard_2027_ext.jsonl``, no completion flag, refreshed by
hand) plus ``--finals-dir data/features/ncaab/boxscores`` (written by the daily box capture).

    python forward_status.py draft --data-root E:/MP          # rebuild an undated j1_draft.json
    python forward_status.py status --events FILE --finals-dir DIR [--data-root E:/MP]
    python forward_status.py status --events FILE --rehearse-season 2026 --after 2025-12-08

``status`` without a rehearsal refuses until the spec has both dates.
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
MIN_GAMES, MIN_DATES = 3500, 60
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
    "scripts/ncaab_research/candidates_261204/forward_status.py",
    "src/model_prediction/models/ncaab_v7_serving.py",
    "src/model_prediction/models/ncaab_v7_multiseason.py",
    "src/model_prediction/models/ncaab_v7_shadow.py",
    "src/model_prediction/features/ncaab_scoreboard_stats.py",
    "src/model_prediction/models/ncaab_spread_v6.py",
    "config/models/ncaab-spread-v6.json",
    "outputs/ncaab/ncaab_v7_multiseason_frozen.json",
    "data/archive/ncaab_v7_prior_seasons.jsonl.gz",
)
# untracked static tables, hashed byte for byte under the data root
DATA_PINS = {
    "data/research/ncaab_external/cbbdata/data__teams/all_44136fa355b3.parquet": (
        "3688e30d662b122bc86a62e06b480f12437d70f951395dd7f3e465af10cb0ab4"
    ),
    "data/research/ncaab_market/feature_lab_261127/library.parquet": (
        "bbca9a5dd909ad6afdfa8968896a322cf931c307ba3a65444f33380fd5eb012b"
    ),
}
# the 2025-26 Division I list (population and 2026-27 rating history); see ``list_sha``
D1_LIST_SHA256 = "efe11e59b9fa7bd0e18f0b50601c52bb3068f4d8a7ad04ce22c64cfa9674a53a"
DRAFT_STATUS = "DRAFT_NOT_REGISTERED"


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


def list_sha(ids: Iterable[str]) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def check_pins(spec: Mapping[str, Any], *, data_root: Path | None = None) -> dict[str, list[str]]:
    """Drifted repo files, team list and data tables. Without a data root the tables are listed unchecked."""
    bad = drifted(spec["files_sha256"])
    if list_sha(spec["d1_team_ids"]) != D1_LIST_SHA256:
        bad.append("d1_team_ids")
    unchecked: list[str] = []
    for rel, want in DATA_PINS.items():
        if data_root is None:
            unchecked.append(rel)
        elif not (data_root / rel).is_file() or lc.sha256_file(data_root / rel) != want:
            bad.append(rel)
    return {"drifted_files": sorted(bad), "unchecked_data_files": sorted(unchecked)}


def overwrite_refusal(path: Path) -> str | None:
    """Why ``draft`` must not rewrite the spec at ``path``: a date or another status is a registration record."""
    if not path.exists():
        return None
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return "the existing spec cannot be read"
    if spec.get("status") != DRAFT_STATUS:
        return f"the existing spec has status {spec.get('status')!r}"
    dated = [k for k in ("registered_after_date", "capture_complete_after_date") if spec.get(k) is not None]
    return f"the existing spec has {', '.join(dated)} set" if dated else None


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


def final_ids(finals_dir: Path, *, allow_locked: bool) -> set[str]:
    """Event ids that have a local box file under ``<day>/<event_id>.json``, from names alone."""
    out: set[str] = set()
    for day in finals_dir.iterdir():
        if day.is_dir() and (allow_locked or not lc.is_locked(None, day.name)):
            out.update(p.stem for p in day.glob("*.json") if not p.name.startswith("."))
    return out


def window_start(spec: Mapping[str, Any]) -> str | None:
    """The later of registration and the last one-time snapshot; games on or before it do not count."""
    days = (spec.get("registered_after_date"), spec.get("capture_complete_after_date"))
    return None if any(d is None for d in days) else max(days)


def count_eligible(
    events: Iterable[Mapping[str, Any]],
    d1: set[str],
    season: int,
    after: str,
    finals: set[str] | None = None,
) -> dict[str, Any]:
    """Completed Division I games of ``season`` on Eastern days strictly after ``after``. Counts only.

    Completion is membership in ``finals`` when given (a schedule without a completed flag), else the flag.
    """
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
        if finals is None and "completed" not in e:
            raise ValueError("the schedule has no completed flag: name the final box files with --finals-dir")
        if e["completed"] if finals is None else eid in finals:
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
    teams = d1_teams(iter_events(board, allow_locked=False), D1_PRIOR_SEASON)
    if list_sha(teams) != D1_LIST_SHA256:
        raise ValueError("the rebuilt team list differs from the pinned list")
    for rel, want in DATA_PINS.items():
        if lc.sha256_file(data_root / rel) != want:
            raise ValueError(f"{rel} differs from its pin")
    return {
        "status": DRAFT_STATUS,
        "needs": "the operator's yes",
        "registered_after_date": None,
        "capture_complete_after_date": None,
        "season": SEASON,
        "read_not_before": READ_NOT_BEFORE,
        "min_games": MIN_GAMES,
        "min_dates": MIN_DATES,
        "data_files_sha256": dict(DATA_PINS),
        "files_sha256": {rel: sha_file(REPO / rel) for rel in PINNED_FILES},
        "d1_rule": f"teams with at least {D1_MIN_GAMES} completed scoreboard games in {D1_PRIOR_SEASON - 1}-"
        f"{str(D1_PRIOR_SEASON)[2:]}",
        "d1_team_ids_sha256": D1_LIST_SHA256,
        "d1_team_ids": teams,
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
    s.add_argument("--finals-dir", type=Path)
    s.add_argument("--data-root", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "draft":
        refusal = overwrite_refusal(SPEC)
        if refusal:
            print(f"REFUSED: {refusal}; draft would overwrite it", file=sys.stderr)
            return 2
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
        season, after = spec["season"], window_start(spec)
        if args.after or after is None:
            print(
                "REFUSED: not registered or no complete capture yet; no forward window exists",
                file=sys.stderr,
            )
            return 2
    finals = None if args.finals_dir is None else final_ids(args.finals_dir, allow_locked=not rehearsal)
    try:
        out = count_eligible(
            iter_events(args.events, allow_locked=not rehearsal),
            set(spec["d1_team_ids"]),
            season,
            after,
            finals,
        )
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    out.update(
        status=spec["status"],
        rehearsal=rehearsal,
        season=season,
        after=after,
        read_not_before=spec["read_not_before"],
        **check_pins(spec, data_root=args.data_root),
    )
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
