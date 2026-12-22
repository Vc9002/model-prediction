"""Hash-chained log and saved-game checks of the forward test, shared by the runner and the sealed read.

ROOT/chain.jsonl holds one JSON object per line: seq, utc, kind, event_id, data, prev, hash. ``hash`` is the
SHA-256 of the line without ``hash`` as canonical JSON (sorted keys, no spaces, no NaN, ASCII escapes).
ROOT/games/<event_id>/ holds one saved forecast; its SHA256SUMS hash is in that game's ``saved`` line.
The chain shows order and later edits on a local clock only; it is not an outside witness.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

CHAIN = "chain.jsonl"
GAMES = "games"
SUMS = "SHA256SUMS"
ZERO = "0" * 64


class ChainError(Exception):
    """The log or a saved game is not what was written."""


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
    return record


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
    sums = folder / SUMS
    if not sums.is_file() or sha256_file(sums) != saved["data"]["files_sha256"]:
        raise ChainError(f"saved game {saved['event_id']}: {SUMS} is missing or changed")
    listed = dict(line.split("  ", 1)[::-1] for line in sums.read_text().splitlines())
    present = {p.name for p in folder.iterdir()} - {SUMS}
    if present != set(listed) or any(sha256_file(folder / name) != want for name, want in listed.items()):
        raise ChainError(f"saved game {saved['event_id']}: files changed since the save")
    return folder
