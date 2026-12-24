"""Capture today's MLB batting orders into their own archive, apart from the forward test.

Runs the existing `scripts/capture_mlb_lineups.py` unchanged, with the Eastern date and an archive under the
runtime root. It never writes the script's own default archive, which the daily pipeline uses. Nothing in the
forward test reads what it saves, so it is not on the test's hash list and a failure here halts nothing.
Needs the project environment. Meant to run hourly from about 15:00 UTC.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "capture_mlb_lineups.py"
ARCHIVE = Path("research") / "mlb_batting_orders" / "lineups.jsonl"  # under the runtime root
SHARED = ("data", "point_in_time", "mlb_lineups.jsonl")  # the script's own default, never ours
EASTERN = ZoneInfo("America/New_York")


def main(
    argv: list[str] | None = None, *, now: datetime | None = None, run: Callable = subprocess.run
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, help="default: under MODEL_PREDICTION_RUNTIME_ROOT")
    args = parser.parse_args(argv)
    root = os.environ.get("MODEL_PREDICTION_RUNTIME_ROOT")
    if args.archive is None and not root:
        print("refused: set MODEL_PREDICTION_RUNTIME_ROOT or pass --archive", file=sys.stderr)
        return 1
    archive = (args.archive or Path(root) / ARCHIVE).resolve()
    if tuple(part.lower() for part in archive.parts[-3:]) == SHARED:
        print("refused: that is the daily pipeline's own lineup archive", file=sys.stderr)
        return 1
    # The date the games are listed under; the script's own default is the UTC date.
    day = (now or datetime.now(UTC)).astimezone(EASTERN).date().isoformat()
    command = [sys.executable, str(SCRIPT), "--date", day, "--archive", str(archive)]
    return run(command, check=False, timeout=600).returncode


if __name__ == "__main__":
    raise SystemExit(main())
