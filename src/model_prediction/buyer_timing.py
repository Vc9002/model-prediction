"""One log line per finished auto-buyer step, so a slow or killed run shows where its time went.

The lines go to stderr: the supervisor writes both streams to the run's log, and the worker's stdout
stays its single JSON result line. Each is written as its step ends, because a run killed at the time
limit never reaches that result line. Nothing here may stop a buy, so a failed write is dropped.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

# Not a bare JSON line: log readers take lines that start with "{" for the worker's result.
LINE_PREFIX = "buyer_timing "


def _write_step(step: str, started: float) -> None:
    try:
        record = {
            "step": step,
            "seconds": round(time.monotonic() - started, 1),
            "ended_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        sys.stderr.write(f"{LINE_PREFIX}{json.dumps(record)}\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001, S110 - timing is only a log line; the step's own outcome must stand
        pass


@contextmanager
def timed_step(step: str) -> Iterator[None]:
    """Log how long the block took, whether it returned or raised; its exception passes through."""
    started = time.monotonic()
    try:
        yield
    finally:
        _write_step(step, started)
