"""quick-261127-daily-ncaaf: render card.md from the committed read outputs (no outcome is re-read)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "outputs" / "ncaaf" / "daily_261127"
sys.path.insert(0, str(REPO / "scripts" / "ncaaf_research"))


def f(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def ci(v: dict, key: str, nd: int = 2, signed: bool = True) -> str:
    c = v.get(key)
    if not c:
        return "n/a"
    return f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]" if signed else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


HEAD = (
    "| Rule | Sizing | Days | Bets | Staked U | PnL U | ROI % [game CI] | Mean U/day | Median U/active day | "
    "% positive active days [day CI] | Worst day | Max DD | Daily Sharpe | Longest losing streak |"
)
SEP = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"


def row(name: str, sizing: str, v: dict) -> str:
    if not v or not v.get("bets"):
        return f"| {name} | {sizing} | {v.get('days', '')} (0 active) | 0 | 0 | 0 | | | | | | | | |"
    pos = v.get("pct_positive_active_days")
    return (
        f"| {name} | {sizing} | {v['days']} ({v['active_days']} active) | {v['bets']} | {v['staked']:.2f} | "
        f"{v['pnl']:+.2f} | {f(v['roi_pct'], 1)} {ci(v, 'ci95_roi_pct_by_game', 1)} | {f(v['mean_daily_pnl'])} | "
        f"{f(v['median_active_daily_pnl'])} | {pos:.0f}% {ci(v, 'ci95_pct_positive_days_by_day', 0, signed=False)} | "
        f"{f(v['worst_day'])} | {v['max_drawdown']:.2f} | {f(v.get('daily_sharpe_active'))} | "
        f"{v['longest_losing_streak_active_days']} |"
    )


def main() -> int:
    import ncaaf_common_261127 as nc

    r = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
    dev = json.loads((OUT / "dev_result.json").read_text(encoding="utf-8"))
    null = json.loads((OUT / "null_selection_sim.json").read_text(encoding="utf-8"))
    rule = json.loads((HERE / "rule_daily_261127.json").read_text(encoding="utf-8"))
    pin = json.loads((HERE / "pinned_rules_261127.json").read_text(encoding="utf-8"))
    L = ["# NCAAF daily rerun card (generated from result.json / dev_result.json)", ""]
    L += [
        (
            f"Rule sha {r['rule_sha256'][:12]}, pinned sha {r['pinned_sha256'][:12]}; reads: dev "
            f"{dev['read']['claimed_utc']}, test {r['read']['claimed_utc']}."
        ),
        "",
    ]
    L += [
        f"Dev days: {', '.join(rule['split']['dev_days'])}",
        "",
        f"Test days: {', '.join(rule['split']['test_days'])}",
        "",
    ]
    for part in ("dev", "test", "all"):
        L += [f"## {part.upper()} days", "", HEAD, SEP]
        for sz in ("flat", "edge"):
            L.append(row(f"pinned {r['pinned_' + sz]['rule_id']}", sz, r[f"pinned_{sz}"][part]))
            for tier in ("main", "flat"):
                L.append(
                    row(
                        f"served as served, {tier} tier (champion history)",
                        sz,
                        r[f"served_hist_{tier}_{sz}_{part}"],
                    )
                )
            L.append(row("buyer NCAAF gate on S", sz, r[f"buyer_gate_{sz}_{part}"]))
            for m in ("S", "R", "C"):
                L.append(row(f"{m}, every key with p >= ask + fee", sz, r[f"model_{m}_any_edge_{sz}_{part}"]))
        L.append("")
    L += ["## Expanding walk-forward (rule for day d chosen on days < d)", "", HEAD, SEP]
    for sz in ("flat", "edge"):
        w = r[f"walk_forward_{sz}"]
        L.append(row("walk-forward, days 5-20", sz, w["stats_all"]))
        L.append(row("walk-forward, test days", sz, w["stats_test_days"]))
    L += ["", "Walk-forward daily choices (flat):", ""]
    L += [
        f"- {s['date']}: {s['rule']} -> {s['bets']} bets, {s['pnl']:+.2f}U"
        for s in r["walk_forward_flat"]["series"]
    ]
    L += [
        "",
        "## Pinned rule daily series (all 20 days)",
        "",
        "| Date | Bets | W-L | Staked U flat / edge | PnL U flat / edge |",
        "|---|---|---|---|---|",
    ]
    for a, b in zip(r["pinned_flat"]["all_series"], r["pinned_edge"]["all_series"], strict=True):
        L.append(
            f"| {a['date']} | {a['bets']} | {a['wins']}-{a['losses']} | {a['staked']:.2f} / {b['staked']:.2f} | "
            f"{a['pnl']:+.2f} / {b['pnl']:+.2f} |"
        )
    L += [
        "",
        "## Served as served, Main tier, per game day (flat / edge)",
        "",
        "| Date | Bets | W-L | PnL U flat / edge |",
        "|---|---|---|---|",
    ]
    for a, b in zip(r["served_hist_main_flat_series"], r["served_hist_main_edge_series"], strict=True):
        L.append(
            f"| {a['date']} | {a['bets']} | {a['wins']}-{a['losses']} | {a['pnl']:+.2f} / {b['pnl']:+.2f} |"
        )
    L += [
        "",
        "## Per ISO week (flat / edge, units)",
        "",
        "| Rule | " + " | ".join(f"W{w}" for w in range(43, 49)) + " |",
        "|---|" + "---|" * 6,
    ]
    for name, kf, ke in (
        ("pinned", r["pinned_flat"]["all"], r["pinned_edge"]["all"]),
        ("served Main", r["served_hist_main_flat_all"], r["served_hist_main_edge_all"]),
        ("served Flat", r["served_hist_flat_flat_all"], r["served_hist_flat_edge_all"]),
        ("buyer gate", r["buyer_gate_flat_all"], r["buyer_gate_edge_all"]),
    ):
        cells = []
        for w in range(43, 49):
            k = f"2026-W{w}"
            a, b = kf["weekly_pnl"].get(k), ke["weekly_pnl"].get(k)
            cells.append("-" if a is None else f"{a:+.2f} / {b:+.2f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Served as served by model (all days, flat / edge units)", ""]
    for tier in ("main", "flat"):
        fl, ed = r[f"served_hist_{tier}_flat_by_model"], r[f"served_hist_{tier}_edge_by_model"]
        L.append(f"- {tier}: " + "; ".join(f"{m} {fl[m]:+.2f} / {ed[m]:+.2f}" for m in fl))
    L += [
        "",
        "## Feature candidates",
        "",
        "| Candidate | Accuracy: MAE improvement vs control, all [date CI] | W2 | W3 | Brier at line, all [CI] | Holm p (K_c 4) | Verdict | Flat PnL (bets) | Edge PnL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in r["feature_accuracy"].items():
        fl, ed = r[f"feature_{name}_flat"], r[f"feature_{name}_edge"]
        a = v["all"]
        L.append(
            f"| {v['label']} | {a['estimate']:+.3f} [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}] (n {a['n']}) | "
            f"{v['W2']['estimate']:+.3f} | {v['W3']['estimate']:+.3f} | {v['all_brier_at_line']['estimate']:+.4f} "
            f"{ci(v['all_brier_at_line'], 'ci95', 4)} | {v['holm_p']:.3f} | {v['verdict']} | {fl['pnl']:+.2f} "
            f"({fl['bets']}, ROI {f(fl['roi_pct'], 1)}%) | {ed['pnl']:+.2f} |"
        )
    L += ["", "## Selection yardsticks", ""]
    for sz in ("flat", "edge"):
        ns = null["summary"][sz]
        L.append(
            f"- {sz}: dev-best on real dev days {pin['pinned'][sz]['dev_mean_daily_pnl']:+.3f}U/day; no-edge simulation "
            f"dev-best median {ns['dev_best_mean_daily_median']:+.2f} (q90 {ns['dev_best_mean_daily_q90']:+.2f}), test "
            f"median {ns['test_mean_daily_median']:+.2f} [q10 {ns['test_mean_daily_q10_q90'][0]:+.2f}, q90 "
            f"{ns['test_mean_daily_q10_q90'][1]:+.2f}]"
        )
    L.append(
        f"- expected max null daily Sharpe of K = 600 rules over 12 dev days: {pin['expected_max_null_daily_sharpe_dev']:.2f}"
    )
    L.append(f"- test-family Holm (K_test 2): {r['test_family_holm']}")
    L.append(
        f"- rebated-fee sensitivity, pinned test days: flat {r['pinned_flat']['test_rebated_fee']}, edge {r['pinned_edge']['test_rebated_fee']}"
    )
    text = "\n".join(L) + "\n"
    nc.assert_no_american_odds(text)
    (OUT / "card.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
