"""Print the nightly NBA live-buyer digest for an ET date. Read-only.

python scripts/nightly_digest.py --runtime-root E:/model-prediction-runtime --date 2026-12-05 [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_prediction.portfolio.nightly_digest import (
    build_nightly_digest,
    digest_to_dicts,
    format_nightly_digest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--date", required=True, help="ET slate date, YYYY-MM-DD")
    parser.add_argument("--sport", default="nba")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    slate = date.fromisoformat(args.date)
    lines = build_nightly_digest(args.runtime_root, slate, sport=args.sport)
    print(json.dumps(digest_to_dicts(lines), indent=2) if args.json else format_nightly_digest(slate, lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
