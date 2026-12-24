"""The MLB new-games test's record: a hash-chained log, one folder per morning and a second copy.

ROOT/chain.jsonl holds one JSON object per line: seq, utc, kind, event_id, data, prev, hash. ``hash`` is the
SHA-256 of the line without ``hash`` as canonical JSON. ROOT/days/<date>/ holds what one morning saved; the
hash of its SHA256SUMS is in that morning's ``run`` line. Box scores are only ever added: a corrected one is
a new line in a later morning's folder, so any morning can be worked out again from the folders up to it.
The chain shows order and later edits on a local clock only; it is not an outside witness.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

CHAIN = "chain.jsonl"
DAYS = "days"
SUMS = "SHA256SUMS"
BOXSCORES = "boxscores.jsonl"
HISTORY = "history/pre2027.jsonl"
READ_STARTED = "forward_read_started.json"
ZERO = "0" * 64
# The runtime root is on E:, a different physical disk. Kept out of OneDrive, whose locks break read-back.
COPY_ROOT = Path(r"C:\Users\Vince\model-prediction-copies\mlb_pa_runs_forward")


class ChainError(Exception):
    """The log or a saved folder is not what was written."""


def copy_root(root: Path, real_root: Path | None) -> Path:
    """Where ``root``'s second copy belongs. A dry run's folder never writes into the real one."""
    if real_root is not None and root.resolve() == real_root.resolve():
        return COPY_ROOT
    return root.with_name(f"{root.name}_copy")


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _line_hash(record: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical({k: v for k, v in record.items() if k != "hash"}))


def _complete(root: Path) -> tuple[bytes, list[dict[str, Any]]]:
    """The newline-terminated part of the log, checked.

    An unterminated last line is an append that a crash cut off, not an edit: it was never part of the log.
    """
    path = root / CHAIN
    blob = path.read_bytes() if path.exists() else b""
    whole = blob[: blob.rfind(b"\n") + 1]
    records: list[dict[str, Any]] = []
    previous = ZERO
    for number, line in enumerate(whole.split(b"\n")[:-1]):
        try:
            record = json.loads(line)
            good = (
                record["seq"] == number
                and record["prev"] == previous
                and record["hash"] == _line_hash(record)
            )
        except (ValueError, KeyError, TypeError) as error:
            raise ChainError(f"log line {number} is unreadable") from error
        if not good:
            raise ChainError(f"log chain broken at line {number}")
        previous = record["hash"]
        records.append(record)
    if records and records[0]["kind"] != "start":
        raise ChainError("the log does not begin with a start line")
    return whole, records


def verify(root: Path) -> list[dict[str, Any]]:
    return _complete(root)[1]


def append(
    root: Path, kind: str, event_id: str | None, data: Mapping[str, Any], *, now: datetime
) -> dict[str, Any]:
    """Add one line and force it to disk. The caller holds the run lock."""
    whole, records = _complete(root)
    if (kind == "start") != (not records):
        raise ChainError("a log takes exactly one start line, first")
    record: dict[str, Any] = {
        "seq": len(records),
        "utc": now.isoformat(),
        "kind": kind,
        "event_id": event_id,
        "data": dict(data),
        "prev": records[-1]["hash"] if records else ZERO,
    }
    record["hash"] = _line_hash(record)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / CHAIN, "a+b") as handle:
        handle.truncate(len(whole))
        handle.write(canonical(record) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    if verify(root)[-1]["hash"] != record["hash"]:
        raise ChainError("the new log line did not read back")
    return record


def write_file(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    if path.read_bytes() != blob:
        raise OSError(f"{path.name} did not read back")


def write_day(root: Path, name: str, files: Mapping[str, bytes]) -> str:
    """Save one morning's folder whole and return the hash of its SHA256SUMS."""
    final = root / DAYS / name
    if final.exists():
        # The caller found no log line for it, so a crash left it. Keep it, out of the way.
        number = 1
        while (aside := final.with_name(f"{name}.unlogged-{number}")).exists():
            number += 1
        os.rename(final, aside)
    temp = final.with_name(f".tmp-{name}")
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True)
    for file_name, blob in files.items():
        write_file(temp / file_name, blob)
    sums = "".join(f"{sha256_bytes(files[n])}  {n}\n" for n in sorted(files)).encode()
    write_file(temp / SUMS, sums)
    os.rename(temp, final)
    return sha256_bytes(sums)


def check_folder(folder: Path, files_sha256: str) -> None:
    sums = folder / SUMS
    if not sums.is_file() or sha256_bytes(sums.read_bytes()) != files_sha256:
        raise ChainError(f"saved folder {folder.name}: {SUMS} is missing or changed")
    listed = dict(line.split("  ", 1)[::-1] for line in sums.read_text().splitlines())
    present = {p.name for p in folder.iterdir()} - {SUMS}
    if present != set(listed) or any(
        sha256_bytes((folder / name).read_bytes()) != want for name, want in listed.items()
    ):
        raise ChainError(f"saved folder {folder.name}: files changed since the save")


def runs(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [r for r in records if r["kind"] == "run"]


def check_saved(root: Path, records: list[dict[str, Any]]) -> None:
    """Every saved folder and the frozen history file still match the log."""
    for record in runs(records):
        check_folder(root / DAYS / record["event_id"], record["data"]["files_sha256"])
    history = root / HISTORY
    if records and (
        not history.is_file() or sha256_bytes(history.read_bytes()) != records[0]["data"]["history_sha256"]
    ):
        raise ChainError("the frozen pre-2027 rows are missing or changed")


def check_not_ahead(root: Path, copy: Path) -> None:
    """A sound second copy with a line this log lacks means the log lost it, so nothing more may be added.

    A damaged copy stops the same way: it may hold what the log lost, so it is not written over. A copy
    that is only behind, missing or unreachable says nothing against the log.
    """
    whole = _complete(root)[0]
    try:
        theirs = _complete(copy)[0]
    except OSError:
        return
    except ChainError as error:
        raise ChainError(f"the second copy of the log is damaged and is left as it is: {error}") from None
    if not whole.startswith(theirs):
        raise ChainError("the second copy of the log has lines the log does not")


def mirror(root: Path, copy: Path) -> None:
    """Bring the second copy up to the first.

    Never writes over a damaged copy, or a sound one with something shorter or other.
    """
    check_not_ahead(root, copy)
    whole, records = _complete(root)
    path = copy / CHAIN
    old = path.read_bytes() if path.exists() else b""
    if records and not (copy / HISTORY).exists():
        write_file(copy / HISTORY, (root / HISTORY).read_bytes())
    for record in runs(records):
        final = copy / DAYS / record["event_id"]
        if not final.exists():
            temp = final.with_name(f".tmp-{final.name}")
            shutil.rmtree(temp, ignore_errors=True)
            for source in (root / DAYS / final.name).iterdir():
                write_file(temp / source.name, source.read_bytes())
            check_folder(temp, record["data"]["files_sha256"])
            os.rename(temp, final)
    if old != whole:  # the log last: a copied line never points at a folder that is not there
        temp = copy / f".{CHAIN}.tmp"
        write_file(temp, whole)
        os.replace(temp, path)


def check_copy(root: Path, copy: Path) -> None:
    """Both copies hold the same log and the same folders, byte for byte."""
    records = verify(root)
    mine, theirs = root / CHAIN, copy / CHAIN
    if not theirs.is_file() or theirs.read_bytes() != mine.read_bytes():
        raise ChainError("the second copy of the log differs or lags")
    check_saved(copy, records)


def version_of(row: Mapping[str, Any]) -> str:
    """Identity of a box score by what the model reads, so a plain re-fetch is not a new version."""
    keep: dict[str, Any] = {
        key: row.get(key)
        for key in ("game_start_utc", "status", "venue_id", "official_date", "season", "scheduled_innings")
    }
    for name in ("home", "away"):
        side = row.get(name) or {}
        keep[name] = {key: side.get(key) for key in ("team_id", "runs", "pitcher_order", "batting_order")}
        keep[name]["players"] = sorted(
            ([p.get("player_id"), p.get("batting"), p.get("pitching")] for p in side.get("players") or ()),
            key=lambda player: str(player[0]),
        )
    return sha256_bytes(canonical(keep))


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    """One row at a time: the box-score file is large and only small parts of each row are kept."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def logged_rows(root: Path, records: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """The frozen pre-2027 rows, then every box score the mornings added, oldest first."""
    yield from read_rows(root / HISTORY)
    for record in runs(records):
        yield from read_rows(root / DAYS / record["event_id"] / BOXSCORES)


def has_box_score(row: Mapping[str, Any]) -> bool:
    return any((row.get(side) or {}).get("pitcher_order") for side in ("home", "away"))
