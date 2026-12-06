"""Render outputs/ncaab/focus_261127/doc_tables.md from read_result.json (reporting only; no outcome access).

python report.py
"""

from __future__ import annotations

from typing import Any

import compare
import focus_common as c

RULE_LABEL = {
    "served_as_served_legacy_every_key": "Served as served, every key (legacy, earlier docs)",
    "served_as_served_one_per_game_market": "Served as served, one per game-market (fixed)",
    "control_served_prob_fixed_rule": "Control: served p, rule p - ask - fee >= 0",
    "research_fixed_rule": "**RESEARCH**, same rule",
    "research_unshrunk_fixed_rule_SENSITIVITY": "Research unshrunk SD (sensitivity)",
}


def f(x: Any, nd: int = 2, sign: bool = True) -> str:
    if x is None:
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(v: Any, nd: int = 2) -> str:
    return "-" if not v or v[0] is None else f"[{v[0]:+.{nd}f}, {v[1]:+.{nd}f}]"


def label(name: str) -> str:
    if name.startswith("research_pinned_"):
        return f"Research pinned `{name.removeprefix('research_pinned_')}`"
    return RULE_LABEL.get(name, name)


def acc_table(res: dict[str, Any], windows: tuple[str, ...]) -> list[str]:
    out = [
        (
            "| Market | Window (games / dates) | Served MAE / bias | Research MAE / bias | dMAE served - research [95% CI] "
            "| Served Brier / log-loss / hit | Research Brier / log-loss / hit | dBrier [95% CI] |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in c.MARKETS:
        for w in windows:
            b = res[m]["windows"].get(w)
            if not b:
                continue
            a = b["accuracy"]
            if not isinstance(a, dict):
                out.append(f"| {m} | {w} | {a} | | | | | |")
                continue
            if not a.get("games"):
                continue
            rk = "research_m6_point" if m == "moneyline" else "research"
            s, r = a["mean"]["served"], a["mean"][rk]
            ps, pr = a["prob"]["served"], a["prob"]["research"]
            pm, pb = a["paired"]["mae"], a["paired"]["brier"]
            out.append(
                f"| {m} | {w} ({a['games']} / {a['dates']}) | {s['mae']:.3f} / {s['bias_actual_minus_pred']:+.2f} | "
                f"{r['mae']:.3f} / {r['bias_actual_minus_pred']:+.2f} | {pm['point']:+.3f} {ci(pm['ci95'], 3)} | "
                f"{ps['brier']:.4f} / {ps['logloss']:.4f} / {ps['hit_pct']:.1f}% | {pr['brier']:.4f} / "
                f"{pr['logloss']:.4f} / {pr['hit_pct']:.1f}% | {pb['point']:+.4f} {ci(pb['ci95'], 4)} |"
            )
    return out


def extra_probs(res: dict[str, Any]) -> list[str]:
    out = ["| Market | Source | n | Brier | Log-loss | Hit |", "|---|---|---|---|---|---|"]
    for m in ("spread", "total"):
        a = res[m]["windows"]["all_provisional"]["accuracy"]
        for k, v in a["prob"].items():
            out.append(
                f"| {m} | {k} | {v['n']} | {v['brier']:.4f} | {v['logloss']:.4f} | {v['hit_pct']:.1f}% |"
            )
    return out


def calib_table(res: dict[str, Any]) -> list[str]:
    out = ["| Market | Served (bin: n, predicted vs observed) | Research |", "|---|---|---|"]
    for m in c.MARKETS:
        a = res[m]["windows"]["all_provisional"]["accuracy"]

        def fmt(bins: list[dict]) -> str:
            return "; ".join(f"{b['bin']}: {b['n']}, {b['pred_pct']:.1f} vs {b['obs_pct']:.1f}" for b in bins)

        out.append(
            f"| {m} | {fmt(a['prob']['served']['calibration_bins'])} | {fmt(a['prob']['research']['calibration_bins'])} |"
        )
    return out


def pnl_table(res: dict[str, Any], m: str, w: str) -> list[str]:
    b = res[m]["windows"].get(w)
    if not b:
        return []
    out = [
        f"**{m}, {w} ({len(b['days'])} days)**",
        "",
        (
            "| Rule | Bets | W-L | Net U flat | ROI | Mean/day [95% CI] | Median/day | Positive days [CI] | Worst day "
            "| Max DD | Edge-scaled staked / net U |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rr in b["pnl"]["rules"].items():
        s, e = rr["flat"], rr["edge"]
        pos = (
            "-"
            if s.get("pct_positive_bet_days") is None
            else f"{s['pct_positive_bet_days']:.0f}% of {s['bet_days']} {ci(s['pct_positive_bet_days_ci95'], 0)}"
        )
        out.append(
            f"| {label(name)} | {s['bets']} | {s['wins']}-{s['losses']} | {s['units_net']:+.2f} | "
            f"{f(s.get('roi_pct'), 1)}% | {f(s.get('mean_daily'))} {ci(s.get('mean_daily_ci95'))} | "
            f"{f(s.get('median_daily'))} | {pos} | {f(s.get('worst_day'))} | {f(s.get('max_drawdown'), 2, False)} | "
            f"{e['staked']:.1f} / {e['units_net']:+.2f} |"
        )
    return out


def paired_table(res: dict[str, Any]) -> list[str]:
    out = [
        "| Market | Window | Pair (flat unless noted) | Mean daily diff [95% CI] | p | MDE (80%, two-sided 5%) |",
        "|---|---|---|---|---|---|",
    ]
    for m in c.MARKETS:
        for w in ("all_provisional", "test"):
            b = res[m]["windows"].get(w)
            if not b:
                continue
            for k, v in b["pnl"]["paired"].items():
                if v.get("ci95") is None:
                    continue
                out.append(
                    f"| {m} | {w} | {k.replace('-minus-', ' - ')} | {v['mean']:+.2f} {ci(v['ci95'])} | "
                    f"{v['p_two_sided']:.2f} | {v['mde_mean_daily_80pct']:.2f} |"
                )
    return out


def series_table(res: dict[str, Any], m: str) -> list[str]:
    b = res[m]["windows"]["all_provisional"]["pnl"]["rules"]
    names = ["served_as_served_one_per_game_market", "control_served_prob_fixed_rule", "research_fixed_rule"]
    out = [
        f"**{m}** (flat 1U; edge-scaled in brackets)",
        "",
        (
            "| Game day | Served bets / PnL | Control bets / PnL | Research bets / staked / PnL | Research cum flat | "
            "Research PnL edge |"
        ),
        "|---|---|---|---|---|---|",
    ]
    cum = 0.0
    sers = {n: b[n]["flat"]["series"] for n in names}
    edge = b["research_fixed_rule"]["edge"]["series"]
    for i, r in enumerate(sers["research_fixed_rule"]):
        cum += r["pnl"]
        s, ct = sers[names[0]][i], sers[names[1]][i]
        tag = " (dev)" if r["date"] <= c.DEV_LAST else ""
        out.append(
            f"| {r['date']}{tag} | {s['bets']} / {s['pnl']:+.2f} | {ct['bets']} / {ct['pnl']:+.2f} | "
            f"{r['bets']} / {r['staked']:.1f} / {r['pnl']:+.2f} | {cum:+.2f} | {edge[i]['pnl']:+.2f} |"
        )
    return out


def rebate_table(res: dict[str, Any]) -> list[str]:
    out = ["| Market | Rule | Flat bets / net U / ROI (rebated fee 0.0209) |", "|---|---|---|"]
    for m in c.MARKETS:
        rb = res[m]["windows"]["all_provisional"]["pnl_rebated_fee"]
        for k, v in rb.items():
            fl = v["flat"]
            out.append(
                f"| {m} | {label(k)} | {fl['bets']} / {fl['units_net']:+.2f} / {f(fl.get('roi_pct'), 1)}% |"
            )
    return out


def family_table(fam: dict[str, Any]) -> list[str]:
    out = ["| Member | Point (> 0 = research better) [95% CI] | n / dates | p | Holm p | Verdict |",
           "|---|---|---|---|---|---|"]  # fmt: skip
    for r in fam["members"]:
        nd = 4 if "brier" in r["member"] else 3 if "mae" in r["member"] else 2
        out.append(
            f"| {r['member']} | {f(r['point'], nd)} {ci(r['ci95'], nd)} | {r['n'] or '-'} / {r['n_days']} | "
            f"{f(r['p'], 3, False)} | {f(r['holm_p'], 3, False)} | {r['verdict']} |"
        )
    return out


def main() -> int:
    r = c.read_json(compare.RESULT)
    res = r["markets"]
    L = [
        "# NCAAB focus: side-by-side tables (generated by report.py from read_result.json)",
        "",
        f"Window: {r['window']}. Rule pin `{r['rule_pin_sha256'][:12]}`. Every day is PROVISIONAL (read earlier).",
        "",
        "## Accuracy (identical called games; > 0 = research more accurate)",
        "",
        *acc_table(res, ("all_provisional", "development", "test", "clean")),
        "",
        "### Every probability source (all provisional days)",
        "",
        *extra_probs(res),
        "",
        "### Calibration bins (>= 5 games)",
        "",
        *calib_table(res),
        "",
        "## Family (K = 9, Holm)",
        "",
        *family_table(r["family"]),
        "",
        "## Daily PnL",
        "",
    ]
    for m in c.MARKETS:
        for w in ("all_provisional", "development", "test", "clean"):
            t = pnl_table(res, m, w)
            if t:
                L += [*t, ""]
    L += ["## Paired daily differences", "", *paired_table(res), "", "## Daily series", ""]
    for m in c.MARKETS:
        L += [*series_table(res, m), ""]
    L += ["## Rebated-fee sensitivity", "", *rebate_table(res), ""]
    c.OUT.mkdir(parents=True, exist_ok=True)
    compare.TABLES.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(compare.TABLES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
