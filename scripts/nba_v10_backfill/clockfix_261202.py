"""One-off offline migration of the NBA v10 movement archive to the corrected clock (quick-261202-t3h).

Operator approval of 2026-12-02: "fix the timestamps in the archive and the code that imports it,
and rerun that study". The archive is a fetch that cannot be repeated byte for byte, so the original
is first copied to ``espn_lines.pre_clockfix.jsonl`` under a pinned sha256, and the new archive is
always rebuilt from that copy into a temp file, verified, and only then swapped in. No network.

The rule is not restated here: ``nba_backfill_odds.correct_tr_line_date`` with
``TR_CLOCK_SHIFT_FROM_UTC`` and ``TR_CLOCK_VERIFIED_BEFORE_UTC`` is the single source, so the
migrated records are exactly what a fresh import produces.

Exit 0 applied or already applied, 2 unexpected input hash (nothing touched), 3 verification failed
(archive untouched).

    E:/MP/.venv/Scripts/python.exe scripts/nba_v10_backfill/clockfix_261202.py \
        --report outputs/nba/lab_261127/clockfix_261202/migration.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta
from fnmatch import fnmatch
from itertools import zip_longest
from pathlib import Path
from types import ModuleType
from typing import Any

from model_prediction.data_sources.nba_backfill_common import read_json, resolve_out_root, write_json_atomic
from model_prediction.data_sources.nba_backfill_odds import (
    TR_CLOCK_SHIFT_FROM_UTC,
    TR_CLOCK_VERIFIED_BEFORE_UTC,
    correct_tr_line_date,
    movement_summary,
    restamp_movement,
)

EXPECTED_PRE_SHA = "bacc1ed435e8948e42ca6f07bb304a6c253cb81526c20085df07153a5b5893d8"
ARCHIVE_NAME = "espn_lines.jsonl"
BACKUP_NAME = "espn_lines.pre_clockfix.jsonl"
TEMP_NAME = "espn_lines.jsonl.clockfix.tmp"
MARKETS = ("spread", "total")
CHANGED_KEYS = frozenset(f"tr_{m}_{kind}" for m in MARKETS for kind in ("movement", "summary"))
PRICE_FIELDS = ("line", "home_implied", "away_implied", "over_implied", "under_implied")
# Post-tip gate: a few real stamps land just after tip, so lateness is counted past a margin, and
# only in the shifted era, because 2016-17 holds real in-game entries.
LATE_TOL = timedelta(minutes=15)
LATE_SHARE_MAX = 0.0005
EXPECTED_PROVENANCE_CHANGES = (
    "generated_at_utc",
    "semantics.tr_[*]_movement",
    "semantics.line_date_raw",
    "per_season.*.tr_stamps_*",
    "per_season.*.tr_*_pre_tip",
)


def _load_provenance() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "nba_v10_clockfix_261202_provenance", Path(__file__).with_name("provenance.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


provenance = _load_provenance()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _terminator(line: bytes) -> bytes:
    if line.endswith(b"\r\n"):
        return b"\r\n"
    return b"\n" if line.endswith(b"\n") else b""


def _instant(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _has_movement(record: dict[str, Any]) -> bool:
    return any(f"tr_{market}_movement" in record for market in MARKETS)


def _ensure_backup(archive: Path, backup: Path, expected_sha: str) -> str | None:
    """None when a backup with the expected hash is in place, else why not. Never rewrites a backup."""
    if backup.exists():
        found = _sha256(backup)
        return None if found == expected_sha else f"backup {backup} has sha256 {found}, not {expected_sha}"
    if not archive.is_file():
        return f"archive not found: {archive}"
    found = _sha256(archive)
    if found != expected_sha:
        return f"unexpected input hash: {archive} has sha256 {found}, not {expected_sha}"
    partial = backup.with_name(backup.name + ".tmp")
    shutil.copyfile(archive, partial)
    if _sha256(partial) != expected_sha:
        partial.unlink()
        return "backup copy does not match the archive"
    os.replace(partial, backup)
    return None


def _rebuild(backup: Path, temp: Path) -> int:
    """Write the corrected archive to ``temp``; returns the records passed through untouched."""
    passed_through = 0
    with backup.open("rb") as source, temp.open("wb") as target:
        for line in source:
            record = json.loads(line)
            if not _has_movement(record):
                passed_through += 1
                target.write(line)
                continue
            start = record.get("event_start_utc")
            for market in MARKETS:
                key = f"tr_{market}_movement"
                if key not in record:
                    continue
                items = restamp_movement(record[key], start)
                record[key] = items
                record[f"tr_{market}_summary"] = movement_summary(items, start)
            target.write(json.dumps(record, sort_keys=True).encode("utf-8") + _terminator(line))
    return passed_through


class _Audit:
    """Field-by-field verification of the rebuilt file against the backup, plus the report counts."""

    def __init__(self) -> None:
        self.problems: list[str] = []
        self.n_records = 0
        self.n_with_movement = 0
        self.unverified: Counter[str] = Counter()
        self.seasons: dict[str, Counter[str]] = defaultdict(Counter)
        self.dst_reorders: list[dict[str, Any]] = []
        self.postseason_2018: list[dict[str, Any]] = []
        self.late: Counter[str] = Counter()
        self.close_match: Counter[str] = Counter()

    def fail(self, event_id: Any, check: str) -> None:
        self.problems.append(f"event {event_id}: {check}")

    def line_pair(self, old_line: bytes, new_line: bytes) -> None:
        old, new = json.loads(old_line), json.loads(new_line)
        eid = old.get("event_id")
        self.n_records += 1
        if new.get("event_id") != eid:
            self.fail(eid, "event_id sequence differs")
            return
        if _terminator(old_line) != _terminator(new_line):
            self.fail(eid, "line terminator changed")
        if set(old) != set(new):
            self.fail(eid, f"record key set differs: {sorted(set(old) ^ set(new))}")
            return
        changed = [k for k in old if k not in CHANGED_KEYS and old[k] != new[k]]
        if changed:
            self.fail(eid, f"fields outside the movement keys changed: {sorted(changed)}")
        if not _has_movement(old):
            if old_line != new_line:
                self.fail(eid, "record without movement is not byte-identical")
        else:
            self.n_with_movement += 1
        start = old.get("event_start_utc")
        tip = _instant(start)
        late_era = tip is not None and tip >= TR_CLOCK_SHIFT_FROM_UTC
        season = self.seasons[str(old.get("season_year"))]
        shifted_here: dict[str, int] = {}
        for market in MARKETS:
            shifted_here[market] = self._market(old, new, market, tip, season)
        if sum(shifted_here.values()):
            season["games_shifted"] += 1
        if late_era:
            self._close_match(old, new)
        if old.get("season_year") == 2018 and late_era:
            self.postseason_2018.append(self._postseason_row(old, new, shifted_here))

    def _market(
        self,
        old: dict[str, Any],
        new: dict[str, Any],
        market: str,
        tip: datetime | None,
        season: Counter[str],
    ) -> int:
        key, summary_key = f"tr_{market}_movement", f"tr_{market}_summary"
        if key not in old:
            return 0
        eid, start = old.get("event_id"), old.get("event_start_utc")
        before, after = old[key], new[key]
        was = Counter((i.get("line_date_utc"), *(i.get(f) for f in PRICE_FIELDS)) for i in before)
        now = Counter((i.get("line_date_raw"), *(i.get(f) for f in PRICE_FIELDS)) for i in after)
        if was != now:
            self.fail(eid, f"{market} item multiset differs")
        if any(i.get("line_date_utc") != correct_tr_line_date(i.get("line_date_raw"), start) for i in after):
            self.fail(eid, f"{market} line_date_utc is not the correction of line_date_raw")
        summary = movement_summary(after, start)
        if new.get(summary_key) != summary:
            self.fail(eid, f"{market} summary is not the summary of the new items")
        if tip is not None and tip < TR_CLOCK_SHIFT_FROM_UTC:
            if old.get(summary_key) != summary:
                self.fail(eid, f"{market} summary changed on a game before the shift instant")
            if any(i.get("line_date_utc") != i.get("line_date_raw") for i in after):
                self.fail(eid, f"{market} stamp changed on a game before the shift instant")
        unverified = sum(i.get("line_date_utc") is None for i in after)
        if unverified:
            self.unverified[str(eid)] += unverified
        shifted = sum(
            i.get("line_date_utc") is not None and i.get("line_date_utc") != i.get("line_date_raw")
            for i in after
        )
        season[f"{market}_stamps_shifted"] += shifted
        season["stamps_shifted"] += shifted
        for label, source in (("before", old.get(summary_key)), ("after", summary)):
            n_pre = (source or {}).get("n_pre_tip") or 0
            season[f"tr_{market}_pre_tip_games_{label}"] += bool(n_pre)
            season[f"tr_{market}_pre_tip_items_{label}"] += n_pre
        raws = [str(i.get("line_date_raw")) for i in after]
        ordered = sorted(raws)
        if raws != ordered:
            self.dst_reorders.append(
                {
                    "event_id": eid,
                    "event_start_utc": start,
                    "market": market,
                    "stamps_out_of_raw_order": [
                        {"raw": i.get("line_date_raw"), "corrected": i.get("line_date_utc")}
                        for i, expected in zip(after, ordered, strict=True)
                        if str(i.get("line_date_raw")) != expected
                    ],
                }
            )
        if tip is not None and tip >= TR_CLOCK_SHIFT_FROM_UTC:
            self.late["n_items"] += len(after)
            for label, items in (("before", before), ("after", after)):
                stamps = (_instant(i.get("line_date_utc")) for i in items)
                self.late[f"n_late_{label}"] += sum(s is not None and s > tip + LATE_TOL for s in stamps)
        return shifted

    def _close_match(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        close = (old.get("selected") or {}).get("close_home_spread")
        if close is None:
            return
        for label, record in (("before", old), ("after", new)):
            last = (record.get("tr_spread_summary") or {}).get("last_pre_tip_line")
            if last is not None:
                self.close_match[f"n_{label}"] += 1
                self.close_match[f"n_match_{label}"] += -last == close

    @staticmethod
    def _postseason_row(old: dict[str, Any], new: dict[str, Any], shifted: dict[str, int]) -> dict[str, Any]:
        row: dict[str, Any] = {
            key: old.get(key)
            for key in ("event_id", "event_start_utc", "away_team", "home_team", "season_type")
        }
        for market in MARKETS:
            items = new.get(f"tr_{market}_movement") or []
            ends: dict[str, Any] = {"first": None, "last": None}
            for label, index in (("first", 0), ("last", -1)):
                if items:
                    item = items[index]
                    ends[label] = {"raw": item["line_date_raw"], "corrected": item["line_date_utc"]}
            row[market] = {
                "stamps_shifted": shifted[market],
                **ends,
                "n_pre_tip_before": (old.get(f"tr_{market}_summary") or {}).get("n_pre_tip"),
                "n_pre_tip_after": (new.get(f"tr_{market}_summary") or {}).get("n_pre_tip"),
            }
        return row

    def share(self, label: str) -> float:
        return self.late[f"n_late_{label}"] / self.late["n_items"] if self.late["n_items"] else 0.0

    def gates(self) -> list[str]:
        out = list(self.problems)
        if self.share("after") >= LATE_SHARE_MAX:
            out.append(
                f"post-tip gate: {self.share('after'):.4%} of late-era stamps are more than 15 min after tip "
                f"after correction (limit {LATE_SHARE_MAX:.2%}; before {self.share('before'):.4%})"
            )
        if self.unverified:
            out.append(
                f"fail-closed gate: {sum(self.unverified.values())} items would be nulled; event_ids "
                f"{sorted(self.unverified)[:50]} ({len(self.unverified)} events)"
            )
        return out

    def report(self) -> dict[str, Any]:
        def rate(num: str, den: str) -> float | None:
            return self.close_match[num] / self.close_match[den] if self.close_match[den] else None

        return {
            "n_records": self.n_records,
            "n_with_movement": self.n_with_movement,
            "n_fail_closed_items": sum(self.unverified.values()),
            "per_season_year": {k: dict(v) for k, v in sorted(self.seasons.items())},
            "dst_reorders": self.dst_reorders,
            "late_era_post_tip": {
                "definition": "movement items (both markets) of games starting at or after the shift instant; "
                "late = stamp more than 15 minutes after the event start",
                "n_items": self.late["n_items"],
                "n_late_before": self.late["n_late_before"],
                "n_late_after": self.late["n_late_after"],
                "share_before": self.share("before"),
                "share_after": self.share("after"),
                "limit_after": LATE_SHARE_MAX,
            },
            "last_pre_tip_spread_vs_close": {
                "definition": "report only: games starting at or after the shift instant with a non-null "
                "selected.close_home_spread and a non-null tr_spread_summary.last_pre_tip_line (old summary "
                "for before, new for after); match = negated last pre-tip line equals close_home_spread exactly",
                "n_before": self.close_match["n_before"],
                "n_match_before": self.close_match["n_match_before"],
                "share_before": rate("n_match_before", "n_before"),
                "n_after": self.close_match["n_after"],
                "n_match_after": self.close_match["n_match_after"],
                "share_after": rate("n_match_after", "n_after"),
            },
            "postseason_2018_moved": self.postseason_2018,
        }


def _verify(backup: Path, temp: Path) -> _Audit:
    audit = _Audit()
    with backup.open("rb") as old, temp.open("rb") as new:
        for old_line, new_line in zip_longest(old, new):
            if old_line is None or new_line is None:
                audit.problems.append("line counts differ")
                break
            audit.line_pair(old_line, new_line)
    return audit


def _key_diff(old: Any, new: Any, prefix: str = "") -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"added": [], "changed": [], "removed": []}
    for key in sorted(set(old) | set(new)):
        path = f"{prefix}{key}"
        if key not in old:
            out["added"].append(path)
        elif key not in new:
            out["removed"].append(path)
        elif isinstance(old[key], dict) and isinstance(new[key], dict):
            for kind, paths in _key_diff(old[key], new[key], f"{path}.").items():
                out[kind] += paths
        elif old[key] != new[key]:
            out["changed"].append(path)
    return out


def _write_provenance(root: Path, only_if_stale: bool) -> dict[str, Any] | None:
    """Regenerate espn_odds/PROVENANCE.json alone; ``provenance.main`` would rewrite every dataset's."""
    path = root / "espn_odds" / "PROVENANCE.json"
    old = read_json(path, {})
    new = json.loads(json.dumps(provenance.espn_odds(root)))
    stamp = "generated_at_utc"
    if only_if_stale and {k: v for k, v in old.items() if k != stamp} == {
        k: v for k, v in new.items() if k != stamp
    }:
        return None
    write_json_atomic(path, new)
    diff = _key_diff(old, new)
    diff["unexpected_provenance_changes"] = sorted(
        p
        for paths in (diff["added"], diff["changed"], diff["removed"])
        for p in paths
        if not any(fnmatch(p, pattern) for pattern in EXPECTED_PROVENANCE_CHANGES)
    )
    return diff


def run(root: Path, expected_sha: str = EXPECTED_PRE_SHA, report: Path | None = None) -> int:
    folder = Path(root) / "espn_odds"
    archive, backup, temp = folder / ARCHIVE_NAME, folder / BACKUP_NAME, folder / TEMP_NAME
    problem = _ensure_backup(archive, backup, expected_sha)
    if problem:
        print(f"refused: {problem}")
        return 2
    try:
        passed_through = _rebuild(backup, temp)
        audit = _verify(backup, temp)
        failures = audit.gates()
        if failures:
            print(f"verification failed ({len(failures)}), archive untouched:")
            for failure in failures[:40]:
                print(f"  {failure}")
            return 3
        sha_after = _sha256(temp)
        current = _sha256(archive)
        if current == sha_after:
            status = "already applied"
        elif current == expected_sha:
            os.replace(temp, archive)
            status = "applied"
        else:
            print(f"refused: archive sha256 {current} is neither the input nor the migrated file")
            return 2
    finally:
        temp.unlink(missing_ok=True)
    diff = _write_provenance(Path(root), only_if_stale=status == "already applied")
    result = {
        "status": status,
        "sha_before": _sha256(backup),
        "sha_after": sha_after,
        "backup": backup.name,
        "clock_shift_from_utc": TR_CLOCK_SHIFT_FROM_UTC.isoformat(),
        "clock_verified_before_utc": TR_CLOCK_VERIFIED_BEFORE_UTC.isoformat(),
        "n_byte_identical": passed_through,
        "provenance_key_diff": diff,
        **audit.report(),
    }
    # A rerun must not overwrite the report of the real migration. If it had to refresh a stale
    # PROVENANCE, any unexpected key change is printed in full below.
    if report is not None and not (status == "already applied" and report.exists()):
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    late = result["late_era_post_tip"]
    close = result["last_pre_tip_spread_vs_close"]
    print(f"{status}: sha_before {result['sha_before']}")
    print(f"{status}: sha_after  {sha_after}")
    print(
        f"records {result['n_records']}, with movement {result['n_with_movement']}, passed through "
        f"byte-identical {passed_through}, fail-closed items {result['n_fail_closed_items']}"
    )
    print(
        f"late-era post-tip share before {late['share_before']} after {late['share_after']} "
        f"(items {late['n_items']})"
    )
    print(f"last pre-tip spread equals close: before {close['share_before']} after {close['share_after']}")
    print(
        f"dst reorders {len(result['dst_reorders'])}, 2018 post-season records moved "
        f"{len(result['postseason_2018_moved'])}"
    )
    print(f"provenance key diff: {'unchanged, not rewritten' if diff is None else json.dumps(diff)[:600]}")
    if diff is not None:
        print(f"unexpected provenance changes: {json.dumps(diff['unexpected_provenance_changes'])}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    # No hash override here: only the archive with the pinned hash may ever be migrated.
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    return run(resolve_out_root(args.out_root), report=Path(args.report) if args.report else None)


if __name__ == "__main__":
    raise SystemExit(main())
