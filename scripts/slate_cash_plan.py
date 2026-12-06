"""Print today's live-buyer slate cash plan. Read-only: no exchange call, no write, no message.

python scripts/slate_cash_plan.py --runtime-root E:/model-prediction-runtime [--json]
    [--now 2026-12-05T21:00:00Z --as-of] [--date 2026-12-05] [--cash 40]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_prediction.portfolio.buyer_reporting import to_utc
from model_prediction.portfolio.slate_cash_plan import (
    build_slate_cash_plan,
    format_slate_cash_plan,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--now", help="ISO UTC moment to plan from (default: the real now)")
    parser.add_argument(
        "--as-of", action="store_true", help="rebuild the open picks as of --now (past moments)"
    )
    parser.add_argument("--date", help="ET slate date, YYYY-MM-DD (default: today at --now)")
    parser.add_argument(
        "--cash", type=float, help="what-if cash on hand in dollars instead of the saved check"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    plan = build_slate_cash_plan(
        args.runtime_root,
        now=to_utc(args.now) if args.now else None,
        slate_date=date.fromisoformat(args.date) if args.date else None,
        as_of=args.as_of,
        cash_override_usd=args.cash,
    )
    print(json.dumps(plan, indent=2) if args.json else format_slate_cash_plan(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
