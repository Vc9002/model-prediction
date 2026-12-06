"""Render outputs/nba/daily_261127/tables.md from results.json (no data access beyond committed JSON)."""

from __future__ import annotations

import json
import math
from typing import Any

import common as c

RESULTS = c.OUT / "results.json"
TABLES = c.OUT / "tables.md"
NAMED_ORDER = [
    "S-spread-all-keys",
    "S-spread-one-per-game",
    "S-total-all-keys",
    "S-total-one-per-game",
    "S-moneyline-one-per-game",
    "S-all-one-per-game",
    "P-best",
    "P-spread",
    "P-total",
    "P-moneyline",
    "P-portfolio",
    "P-risk",
    "A1",
    "A2",
    "walk-forward",
]


def f(x: Any, nd: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{100 * x:+.{max(0, nd - 1)}f}%" if pct else f"{x:+.{nd}f}"


def ci(v: Any, pct: bool = False) -> str:
    if not v:
        return ""
    return f"[{f(v[0], pct=pct)}, {f(v[1], pct=pct)}]"


def day_row(name: str, rule: str, part: str, s: dict[str, Any]) -> str:
    if not s or not s.get("active_days"):
        return f"| {name} | {part} | 0 | - | - | - | - | - | - | - | - |"
    return (
        f"| {name} | {part} | {s['bets']} ({s['active_days']}/{s['slate_days']} d) | {f(s['units'])} | "
        f"{f(s['roi'], pct=True)} | {f(s['mean_day'])} {ci(s['mean_day_ci95'])} | {f(s['median_day'])} | "
        f"{100 * s['pct_pos_days']:.0f}% [{100 * s['pct_pos_ci95'][0]:.0f}, {100 * s['pct_pos_ci95'][1]:.0f}] | "
        f"{f(s['worst_day'])} | {s['max_drawdown']:.2f} | {f(s['sharpe_day'])} / {s['longest_losing_streak']} |"
    )


def main() -> int:
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    out = ["# NBA daily-profit rerun: rendered tables (from results.json)", ""]
    out.append(f"Rule sha256 `{r['rule_sha256'][:12]}`, selection {json.dumps(r['selection'])}")
    out.append("")
    for sizing, key in (
        ("1 U flat", "flat"),
        ("edge-scaled (ledger units x buyer fraction, caps)", "edge_scaled"),
    ):
        out += [
            f"## Daily PnL, {sizing}",
            "",
            "| Rule | Days | Bets (active / slate days) | Units | ROI | Mean day [95%] | Median day | Positive days [95%] | Worst day | Max DD | Sharpe-day / losing streak |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name in NAMED_ORDER:
            n = r["named"].get(name)
            if n is None:
                continue
            for part in ("dev", "test"):
                out.append(day_row(name, n["rule"], part, n[part][key]))
        out.append("")
    out += ["## Rule names", ""]
    for name in NAMED_ORDER:
        if name in r["named"]:
            out.append(f"- **{name}**: {r['named'][name]['rule']}")
    out.append("")
    TABLES.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(TABLES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
