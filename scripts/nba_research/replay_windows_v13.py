"""5 / 7 / 15 / 30-day & Full S27 window replay ending `2026-12-12` (New vs Old ML & Spread).

Combines settled S27 games (`2026-10-21 .. 2026-12-11`) with exact `2026-12-12` pre-tip auto-buyer
replay (`401910090 .. 401910097`) so all trailing windows through tonight are 100% covered.

Percentages (`%`) and cents (`¢`) ONLY. Fee = `0.06 * p * (1 - p)`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from compare_ml_spread_daily import _agg_trades, _pm_trade, _score_ml, _score_spread
from replay_1212_autobuyer import DAY, collect_1212_rows

WINDOWS = (
    ("5d (12-08..12-12)", "2026-12-08"),
    ("7d (12-06..12-12)", "2026-12-06"),
    ("15d (11-28..12-12)", "2026-11-28"),
    ("30d (11-13..12-12)", "2026-11-13"),
    ("Full S27 (10-21..12-12)", "2026-10-21"),
)


def _norm_1212_ml(rows_1212: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows_1212:
        yh = 1.0 if r["win_side"] == "home" else 0.0
        ask_h, ask_a = float(r["ask_h"]), float(r["ask_a"])
        p5_h = float(r["m5"]["p_sel"]) if r["m5"]["side"] == "home" else 1.0 - float(r["m5"]["p_sel"])
        p13_h = float(r["m13"]["p_sel"]) if r["m13"]["side"] == "home" else 1.0 - float(r["m13"]["p_sel"])
        out.append(
            {
                "date": DAY,
                "y": yh,
                "maj": {
                    "v5": _pm_trade(p5_h, ask_h, ask_a, yh, mode="maj"),
                    "nba-ml-v13": _pm_trade(p13_h, ask_h, ask_a, yh, mode="maj"),
                },
                "ev": {
                    "v5": _pm_trade(p5_h, ask_h, ask_a, yh, mode="ev"),
                    "nba-ml-v13": _pm_trade(p13_h, ask_h, ask_a, yh, mode="ev"),
                },
            }
        )
    return out


def _norm_1212_sp(rows_1212: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows_1212:
        yh = 1.0 if r["margin"] > r["line_away"] else 0.0
        ask_h, ask_a = float(r["ask_h"]), float(r["ask_a"])
        # Exact v12 live fill trade dict
        v12_pick_h = r["v12_sel"] == "home"
        v12_t = {
            "pick_h": v12_pick_h,
            "p_sel": float(r["v12_p"]),
            "ask_s": ask_h if v12_pick_h else ask_a,
            "y_sel": 1.0 if r["v12_mark"] == "W" else 0.0,
            "net_pnl": float(r["v12_live_pnl"]),
            "raw_edge": 0.0,
            "net_edge": -0.02,
        }
        p10_h = float(r["m10"]["p_sel"]) if r["m10"]["side"] == "home" else 1.0 - float(r["m10"]["p_sel"])
        p13_h = float(r["m13"]["p_sel"]) if r["m13"]["side"] == "home" else 1.0 - float(r["m13"]["p_sel"])
        out.append(
            {
                "date": DAY,
                "maj": {
                    "nba-anchor-v12-spread": v12_t,
                    "v10_avail": _pm_trade(p10_h, ask_h, ask_a, yh, mode="maj"),
                    "nba-spread-v13": _pm_trade(p13_h, ask_h, ask_a, yh, mode="maj"),
                },
            }
        )
    return out


def _fmt(a: dict[str, Any], *, show_n: bool = False) -> str:
    if a["n"] == 0:
        return "0-0 (+0.00U)"
    pfx = f"{a['n']} / " if show_n else ""
    return f"{pfx}{a['w']}-{a['l']} ({a['wp'] * 100:.1f}%) / **{a['net']:+.2f}U ({a['roi'] * 100:+.1f}%)**"


def main() -> None:
    s27_ml, _ = _score_ml()
    s27_sp, _ = _score_spread()
    ml12, sp12, _ = collect_1212_rows()

    all_ml = s27_ml + _norm_1212_ml(ml12)
    all_sp = s27_sp + _norm_1212_sp(sp12)

    lines = [
        "# NBA Old vs New Window Replay Through `2026-12-12` (`5d / 7d / 15d / 30d / Full S27`)",
        "",
        "Percentages (`%`) and cents (`¢`) ONLY. Includes all settled S27 dates through tonight (`2026-12-12` uses exact pre-tip live/paper auto-buyer replay).",
        "",
        "## 1. Moneyline: Old `v5` (`nba-elo-trend-lr-v5`) vs New `nba-ml-v13`",
        "",
        "| Trailing Window | Days / Games | Winner % (`v5` vs **`v13`**) | Auto-Buyer `v5 [5%,25%)` | **Auto-Buyer `v13 [1.5%,25%)`** | Best-EV All `v5` | **Best-EV All `v13`** |",
        "|---|---:|---|---|---|---|---|",
    ]
    for label, start in WINDOWS:
        sub = [g for g in all_ml if g["date"] >= start]
        n_days = len({g["date"] for g in sub})
        wc5 = _agg_trades([g["maj"]["v5"] for g in sub])["wp"]
        wc13 = _agg_trades([g["maj"]["nba-ml-v13"] for g in sub])["wp"]
        ab5 = _agg_trades([g["maj"]["v5"] for g in sub if 0.05 <= g["maj"]["v5"]["raw_edge"] < 0.25])
        ab13 = _agg_trades(
            [g["maj"]["nba-ml-v13"] for g in sub if 0.015 <= g["maj"]["nba-ml-v13"]["raw_edge"] < 0.25]
        )
        ev5 = _agg_trades([g["ev"]["v5"] for g in sub])
        ev13 = _agg_trades([g["ev"]["nba-ml-v13"] for g in sub])
        lines.append(
            f"| **{label}** | {n_days}d / {len(sub)} | {wc5 * 100:.1f}% vs **{wc13 * 100:.1f}%** "
            f"| {_fmt(ab5, show_n=True)} | {_fmt(ab13, show_n=True)} "
            f"| {ev5['net']:+.2f}U ({ev5['roi'] * 100:+.1f}%) | **{ev13['net']:+.2f}U ({ev13['roi'] * 100:+.1f}%)** |"
        )

    lines += [
        "",
        "## 2. Spread: Old `v12` (`nba-anchor-v12-spread`) vs `v10_avail` vs New `nba-spread-v13`",
        "",
        "| Trailing Window | Days / Games | Old `v12` (`[-25%,25%)`) | `v10_avail` (`[-25%,25%)`) | **New `v13` (`[-25%,25%)` No Floor)** | **New `v13` (`raw>=0%`)** |",
        "|---|---:|---|---|---|---|",
    ]
    for label, start in WINDOWS:
        sub = [g for g in all_sp if g["date"] >= start]
        n_days = len({g["date"] for g in sub})
        a12 = _agg_trades([g["maj"]["nba-anchor-v12-spread"] for g in sub])
        a10 = _agg_trades([g["maj"]["v10_avail"] for g in sub])
        a13 = _agg_trades([g["maj"]["nba-spread-v13"] for g in sub])
        a13_0 = _agg_trades(
            [g["maj"]["nba-spread-v13"] for g in sub if g["maj"]["nba-spread-v13"]["raw_edge"] >= 0.0]
        )
        lines.append(
            f"| **{label}** | {n_days}d / {len(sub)} "
            f"| {_fmt(a12)} | {_fmt(a10)} | {_fmt(a13)} | {_fmt(a13_0, show_n=True)} |"
        )

    out_md = REPO / "outputs" / "nba" / "WINDOWS_THROUGH_1212.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {out_md}")


if __name__ == "__main__":
    main()
