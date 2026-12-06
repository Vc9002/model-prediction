"""Render outputs/ncaab/focus_261127/full/full_tables.md from full_result.json (reporting only, no outcome access).

python fullreport.py
"""

from __future__ import annotations

from typing import Any

import focus_common as c
import fullcohort as fc

OUT_MD = fc.OUT / "full_tables.md"


def f(x: Any, nd: int = 2, sign: bool = True) -> str:
    if x is None:
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(v: Any, nd: int = 2) -> str:
    return "" if not v or v[0] is None else f" [{v[0]:+.{nd}f}, {v[1]:+.{nd}f}]"


def acc_rows(r: dict[str, Any]) -> list[str]:
    out = [
        (
            "| Cohort | Window | Settled games w/ served row + final | Served MAE / bias (ALL its games) | Served Brier (all) | "
            "Same games n | Served MAE | Research MAE | dMAE [95% CI] (MDE) | Served Brier | Research Brier | dBrier [95% CI] | "
            "Hit served / research |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for co in fc.COHORTS:
        for w in ("all", "provisional", "clean"):
            a = r["accuracy"][co][w]
            if not a.get("games_with_final"):
                out.append(f"| {co} | {w} | 0 | | | | | | | | | | |")
                continue
            s, g = a["served_all"], a["same_games"]
            dm, db = g["d_mae"], g["d_brier"]
            out.append(
                f"| {co} | {w} | {a['games_with_final']} ({a['dates']} d) | {f(s['mae'], 3, False)} / {f(s['bias'])} | "
                f"{f(s['brier'], 4, False)} (n {s['n_prob']}) | {g['n']} | {f(g['served_mae'], 3, False)} | "
                f"{f(g['research_mae'], 3, False)} | {f(dm.get('point'), 3)}{ci(dm.get('ci95'), 3)} "
                f"({f(dm.get('mde_80pct'), 3, False)}) | {f(g['served_brier'], 4, False)} | {f(g['research_brier'], 4, False)} | "
                f"{f(db.get('point'), 4)}{ci(db.get('ci95'), 4)} | {f(g['served_hit_pct'], 1, False)}% / "
                f"{f(g['research_hit_pct'], 1, False)}% |"
            )
    return out


def pnl_line(label: str, s: dict[str, Any], e: dict[str, Any] | None = None, extra: str = "") -> str:
    pos = s.get("pct_positive_bet_days")
    pos_s = "-" if pos is None else f"{pos:.0f}% of {s['bet_days']}"
    edge_s = "-" if e is None else f"{e['staked']:.1f} / {e['units_net']:+.2f}"
    return (
        f"| {label} | {s['bets']} | {f(s.get('bets_per_day'), 1, False)} | {s.get('wins', '-')}-{s.get('losses', '-')} "
        f"({f(s.get('hit_pct'), 1, False)}%) | {f(s['units_net'])} | {f(s.get('roi_pct'), 1)}% | {f(s.get('pnl_per_bet'), 3)} | "
        f"{f(s.get('mean_daily'))}{ci(s.get('mean_daily_ci95'))} | {pos_s} | {f(s.get('worst_day'))} | "
        f"{f(s.get('max_drawdown'), 2, False)} | {edge_s}{extra} |"
    )


HDR = [
    (
        "| Rule | Bets | Bets/day | W-L (hit) | Net U flat | ROI | PnL/bet | Mean/day [95% CI] | Positive bet days | "
        "Worst day | Max DD | Edge-scaled staked / net |"
    ),
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]


def view_b_rows(r: dict[str, Any], w: str, only: tuple[str, ...] | None = None) -> list[str]:
    out = list(HDR)
    for v in r["view_b"][w].values():
        rid = v["rule"]["id"]
        if only and not any(o in rid for o in only):
            continue
        out.append(pnl_line(f"{rid} [{v['cohort']}] (eligible {v['eligible_games']})", v["flat"], v["edge"]))
    return out


def view_c_rows(r: dict[str, Any], w: str) -> list[str]:
    out = list(HDR)
    for k, v in r["view_c"][w].items():
        b = ", ".join(f"{a} {n}" for a, n in v["basis"].items())
        rs = v["real_ask_subset"]
        out.append(pnl_line(f"{k} (games {v['games']}, priced {v['priced']}: {b})", v["flat"], v["edge"],
                            f"; real-ask subset {rs['bets']} bets {rs['units_net']:+.2f}U"))  # fmt: skip
    return out


def view_a_rows(r: dict[str, Any]) -> list[str]:
    out = ["| Tier | Price basis | Rows | W-L-P | Flat 1U net (ROI) | Ledger units staked / net | Days | Positive days | Worst day |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for k, v in r["view_a"]["by_tier_basis"].items():
        t, b = k.split("|", 1)
        out.append(f"| {t} | {b} | {v['rows']} | {'-'.join(map(str, v['W-L-P']))} | {v['flat_net_u']:+.2f} ({v['flat_roi_pct']:+.1f}%) | "
                   f"{v['ledger_units_staked']:.1f} / {v['ledger_units_net']:+.2f} | {v['days']} | {f(v['flat_pos_days_pct'], 0, False)}% | "
                   f"{f(v['flat_worst_day'])} |")  # fmt: skip
    out += [
        "",
        "| Tier / model / market | Rows | W-L-P | Flat 1U net (ROI) | Ledger units net |",
        "|---|---|---|---|---|",
    ]
    for k, v in r["view_a"]["by_tier_model_market"].items():
        out.append(f"| {k} | {v['rows']} | {'-'.join(map(str, v['W-L-P']))} | {v['flat_net_u']:+.2f} ({v['flat_roi_pct']:+.1f}%) | "
                   f"{v['ledger_units_net']:+.2f} |")  # fmt: skip
    return out


def family_rows(r: dict[str, Any]) -> list[str]:
    out = ["| Member | Point (> 0 = research better) [95% CI] | n / days | MDE | p | Holm p | Verdict |",
           "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in r["family"]["members"]:
        nd = 4 if "brier" in m["member"] else 3 if "mae" in m["member"] else 2
        out.append(f"| {m['member']} | {f(m['point'], nd)}{ci(m['ci95'], nd)} | {m['n'] or '-'} / {m['n_days']} | "
                   f"{f(m['mde'], nd, False)} | {f(m['p'], 3, False)} | {f(m['holm_p'], 3, False)} | {m['verdict']} |")  # fmt: skip
    return out


def series_rows(r: dict[str, Any]) -> list[str]:
    out = []
    for co, s in r["series_every_game"].items():
        out += [f"**{co}** (real-ask, bet every game, 1U flat)", "",
                "| Day | Served bets / PnL (all) | Served PnL (research's games) | Research bets / PnL |", "|---|---|---|---|"]  # fmt: skip
        for a, b, x in zip(
            s["served_every_game_all"],
            s["served_every_game_same_games"],
            s["research_every_game"],
            strict=True,
        ):
            out.append(
                f"| {a['date']} | {a['bets']} / {a['pnl']:+.2f} | {b['pnl']:+.2f} | {x['bets']} / {x['pnl']:+.2f} |"
            )
        out.append("")
    return out


def main() -> int:
    r = c.read_json(fc.RESULT)
    L = ["# NCAAB full cohort: every settled game (generated by fullreport.py from full_result.json)", "",
         (f"Addendum `{r['addendum_sha256'][:12]}`; last complete day {r['last_complete_day']}; settled D1 games "
         f"{r['settled_d1_games']}. Days <= 2026-11-26 PROVISIONAL, >= 2026-11-27 CLEAN."), "",
         "## Accuracy", "", *acc_rows(r), "", "## Family (K = 12, Holm)", "", *family_rows(r), "",
         "## View B: real ask, every rule (all days)", "", *view_b_rows(r, "all"), "",
         "## View B: clean days only (every-game and t0 rules)", "", *view_b_rows(r, "clean", ("every_game", "fixed_t0", "CONTROL")), "",
         "## View C: proxy full coverage", "", "### all days", "", *view_c_rows(r, "all"), "", "### clean days", "",
         *view_c_rows(r, "clean"), "", "## View A: ledger as served (every settled NCAAB SQLite row)", "", *view_a_rows(r), "",
         "## Daily series (view B, bet every game)", "", *series_rows(r)]  # fmt: skip
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
