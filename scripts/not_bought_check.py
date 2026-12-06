"""Check for live-cohort game markets about to tip with no live order. Read-only: prints alerts only.

    python scripts/not_bought_check.py --runtime-root E:/model-prediction-runtime [--within 10] [--json]
        [--now 2026-12-05T23:55:30Z --as-of]

Alerts are dicts shaped like the buyer's cycle-history alarms; see not_bought_check.py for the stable
``detail`` contract the Telegram widget's de-duplication relies on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_prediction.portfolio.buyer_reporting import to_utc
from model_prediction.portfolio.not_bought_check import check_not_bought, format_not_bought


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--within", type=float, default=10.0, help="minutes to tip (default 10)")
    parser.add_argument("--now", help="ISO UTC moment to check at (default: the real now)")
    parser.add_argument("--as-of", action="store_true", help="replay a past --now from the saved history")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = check_not_bought(
        args.runtime_root,
        now=to_utc(args.now) if args.now else None,
        within_minutes=args.within,
        as_of=args.as_of,
    )
    print(json.dumps(report, indent=2) if args.json else format_not_bought(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
