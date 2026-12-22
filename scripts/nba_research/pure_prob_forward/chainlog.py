"""Hash-chained log and saved-game checks of the forward test, shared by the runner and the sealed read.

ROOT/chain.jsonl holds one JSON object per line: seq, utc, kind, event_id, data, prev, hash. ``hash`` is the
SHA-256 of the line without ``hash`` as canonical JSON (sorted keys, no spaces, no NaN, ASCII escapes).
ROOT/games/<event_id>/ holds one saved forecast; its SHA256SUMS hash is in that game's ``saved`` line.
A second copy of both, on another physical drive, has the same layout, so ``verify`` and ``verify_game``
read it unchanged. ``ROOT/forward_read_started.json`` means the sealed read began: nothing more is appended.
The chain shows order and later edits on a local clock only; it is not an outside witness.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

CHAIN = "chain.jsonl"
GAMES = "games"
SUMS = "SHA256SUMS"
ZERO = "0" * 64
READ_STARTED = "forward_read_started.json"
# The runtime root is on E:, a different physical disk. Kept out of OneDrive, whose locks break read-back.
COPY_ROOT = Path(r"C:\Users\Vince\model-prediction-copies\nba_pure_forward")


class ChainError(Exception):
    """The log or a saved game is not what was written."""


class CopyAhead(ChainError):
    """The second copy's log holds lines the first does not: the first lost or changed lines."""


def copy_root(root: Path, real_root: Path) -> Path:
    """Where ``root``'s second copy belongs. A dry run's folder never writes into the real one."""
    return COPY_ROOT if root.resolve() == real_root.resolve() else root.with_name(f"{root.name}_copy")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def line_hash(record: Mapping[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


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
                record["seq"] == number and record["prev"] == previous and record["hash"] == line_hash(record)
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
    """Add one line and force it to disk. The caller holds the pass lock."""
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
    record["hash"] = line_hash(record)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / CHAIN, "a+b") as handle:
        handle.truncate(len(whole))
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    if verify(root)[-1]["hash"] != record["hash"]:  # read back what was just written
        raise ChainError("the new log line did not read back")
    return record


def _write(path: Path, blob: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    if path.read_bytes() != blob:
        raise OSError(f"{path.name} did not read back")


def mirror_log(root: Path, copy: Path) -> None:
    """Bring the second log up to the first. Never overwrites a sound copy with something shorter or other."""
    whole = _complete(root)[0]
    path = copy / CHAIN
    old = path.read_bytes() if path.exists() else b""
    if old == whole:
        return
    if not whole.startswith(old):
        try:
            verify(copy)
        except ChainError:
            pass  # a damaged copy is rewritten from the checked first log
        else:
            raise CopyAhead("the second copy of the log has lines the log does not")
    copy.mkdir(parents=True, exist_ok=True)
    temp = copy / f".{CHAIN}.tmp"
    _write(temp, whole)
    os.replace(temp, path)


def write_sums(folder: Path) -> str:
    """Write ``SHA256SUMS`` over every other file of ``folder`` and return its own hash."""
    names = sorted(p.name for p in folder.iterdir() if p.name != SUMS)
    blob = "".join(f"{sha256_file(folder / name)}  {name}\n" for name in names).encode()
    with open(folder / SUMS, "wb") as handle:
        handle.write(blob)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(blob).hexdigest()


def verify_game(root: Path, saved: Mapping[str, Any]) -> Path:
    """The folder of a ``saved`` line, after checking every file in it against that line."""
    folder = root / GAMES / str(saved["event_id"])
    _check_folder(folder, saved["data"]["files_sha256"], saved["event_id"])
    return folder


def copy_game(root: Path, copy: Path, event_id: str, files_sha256: str) -> None:
    """Write one save folder a second time, checked, or check the copy already there."""
    final = copy / GAMES / event_id
    if final.exists():
        _check_folder(final, files_sha256, event_id)
        return
    temp = final.with_name(f".tmp-{event_id}")
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True)
    for source in (root / GAMES / event_id).iterdir():
        _write(temp / source.name, source.read_bytes())
    _check_folder(temp, files_sha256, event_id)
    os.rename(temp, final)


def _check_folder(folder: Path, files_sha256: str, event_id: object) -> None:
    sums = folder / SUMS
    if not sums.is_file() or sha256_file(sums) != files_sha256:
        raise ChainError(f"saved game {event_id}: {SUMS} is missing or changed")
    listed = dict(line.split("  ", 1)[::-1] for line in sums.read_text().splitlines())
    present = {p.name for p in folder.iterdir()} - {SUMS}
    if present != set(listed) or any(sha256_file(folder / name) != want for name, want in listed.items()):
        raise ChainError(f"saved game {event_id}: files changed since the save")
