"""Render the tables of the NCAAB daily-profit doc from the one logged read (no outcome access of its own).

python scripts/ncaab_research/daily_261127/report.py     -> outputs/ncaab/daily_261127/doc_tables.md
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import core

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs" / "ncaab" / "daily_261127"
RES = json.loads((OUT / "read_result.json").read_text(encoding="utf-8"))
PRIOR = json.loads((OUT / "prior_proxy.json").read_text(encoding="utf-8"))
SCREEN = json.loads(
    (REPO / "outputs/ncaab/feature_lab_261127/validation_screen.json").read_text(encoding="utf-8")
)
CARRY = json.loads((OUT / "carryover_discovery.json").read_text(encoding="utf-8"))


def f(x, n=2, pct=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    s = f"{x:+.{n}f}" if not pct else f"{x:.0f}%"
    return s


def ci(c, n=2):
    return "-" if not c or c[0] is None else f"[{c[0]:+.{n}f}, {c[1]:+.{n}f}]"


def drow(name, s):
    if not s.get("bets"):
        return f"| {name} | 0 | - | - | - | - | - | - | - | - | - | - |"
    return (
        f"| {name} | {s['bets']} | {s['staked']:.1f} | {f(s['units_net'])} | {f(s.get('roi_pct'), 1)}% | "
        f"{f(s.get('mean_daily'))} {ci(s.get('mean_daily_ci95'))} | {f(s.get('median_daily'))} | "
        f"{s.get('pct_positive_bet_days', 0):.0f}% {ci(s.get('pct_positive_bet_days_ci95'), 0).replace('+', '')} "
        f"({s['bet_days']}/{s['days']} days) | {f(s.get('worst_day'))} | {s.get('max_drawdown', 0):.2f} | "
        f"{f(s.get('sharpe_daily'))} | {s.get('longest_losing_streak_days')} |"
    )


HEAD = (
    "| Rule | Bets | Staked U | Net U | ROI | Mean/day [95% CI] | Median/day | Positive days [CI] | Worst day | "
    "Max DD | Sharpe/day | Longest losing run |\n|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def pnl_tables() -> list[str]:
    out = []
    srv = RES["served"]
    fam = RES["family"]
    labels = [
        ("Served spread v7, every key", srv["spread"]["every_key"]),
        ("Served spread v7, one per game", srv["spread"]["one_per_game_market"]),
        ("Live cohort spread v7 5-12%", srv["spread"]["cohort_live_5_12"]),
        ("Served total v6, every key", srv["total"]["every_key"]),
        ("Served total v6, one per game", srv["total"]["one_per_game_market"]),
        ("Live cohort total v6 5-8% (IN-SAMPLE)", srv["total"]["cohort_live_5_8_IN_SAMPLE"]),
        ("Total v6 5-12% (cohort until 11-26)", srv["total"]["cohort_5_12_until_11_26"]),
        ("Served moneyline v7m, every key", srv["moneyline"]["every_key"]),
        ("Paper cohort v7m >= 12%", srv["moneyline"]["cohort_paper_ge_12"]),
    ]
    for k, v in fam.items():
        if "test" in v and "flat" in v["test"]:
            rule = v.get("rule") or "+".join(v.get("rules", [])) or "walk-forward"
            labels.append((f"PINNED {k} ({rule})", v))
    for win in ("dev", "test", "all"):
        for sz, szn in (("flat", "1U flat"), ("edge", "edge-scaled (ledger units + buyer caps)")):
            rows = [drow(n, v[win][sz]) for n, v in labels if win in v and sz in v[win]]
            if not rows:
                continue
            out.append(f"\n**{win.upper()} days, {szn}**\n\n{HEAD}\n" + "\n".join(rows))
    return out


def accuracy_table() -> str:
    lines = [
        (
            "| Market | Window | Games / days | Model | MAE (served) | dMAE served - model [95% CI] | Bias "
            "(actual - pred) | Brier (served) | dBrier [95% CI] | Hit % (served) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    names = {
        "served": "served",
        "a1": "A1 shift",
        "bc": "bc ridge",
        "c4": "C4 shrink",
        "v10": "V10 beta",
        "m6": "M6 line blend",
    }
    for m, w in RES["accuracy"].items():
        for win in ("dev", "test", "all"):
            if win not in w:
                continue
            a = w[win]
            for s, nm in names.items():
                v = a.get(s)
                if not v or not v.get("n"):
                    continue
                dm, db = v.get("d_mae", {}), v.get("d_brier", {})
                mae = "-" if v.get("mae") is None else f"{v['mae']:.2f} ({v['mae_served']:.2f})"
                lines.append(
                    f"| {m} | {win} | {a['n']} / {a['n_days']} | {nm} | {mae} | "
                    f"{f(dm.get('point'), 3) if dm else '-'} {ci(dm.get('ci95'), 3) if dm else ''} | "
                    f"{f(v.get('bias_actual_minus_pred'))} | {v['brier']:.4f} ({v['brier_served']:.4f}) | "
                    f"{f(db.get('point'), 4)} {ci(db.get('ci95'), 4)} | {v['hit_pct']:.1f} ({v['hit_pct_served']:.1f}) |"
                )
    return "\n".join(lines)


def series_table(key: str) -> str:
    v = RES["family"][key]
    a, b = v["all"]["flat"]["series"], v["all"]["edge"]["series"]
    lines = [
        "| Date (game day) | Bets | Staked U flat | PnL flat | Cum flat | Staked U edge | PnL edge | Cum edge |",
        "|---|---|---|---|---|---|---|---|",
    ]
    cf = ce = 0.0
    for x, y in zip(a, b, strict=True):
        cf += x["pnl"]
        ce += y["pnl"]
        lines.append(
            f"| {x['date']} | {x['bets']} | {x['staked']:.1f} | {f(x['pnl'])} | {f(cf)} | {y['staked']:.2f} | "
            f"{f(y['pnl'])} | {f(ce)} |"
        )
    return "\n".join(lines)


def implied_positive_day() -> str:
    lines = [
        (
            "| Rule (window) | Bets/day | Hit % | Win payout per 1U | P(positive day), implied | Observed positive "
            "days | Daily SD | Days to detect +1U/day | Days to detect +0.25U/day |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in RES["family"]:
        v = RES["family"][key]
        if "all" not in v:
            continue
        s = v["all"]["flat"]
        if not s.get("bets") or not s.get("bet_days"):
            continue
        bpd = s["bets"] / s["bet_days"]
        hit = s["hit_pct"] / 100
        win_pay = 1 / (0.51 + core.fee(0.51)) - 1  # payout at a typical 51c ask
        p = core.p_positive_day(round(bpd), hit, float(win_pay))
        sd = s.get("sd_daily")
        lines.append(
            f"| {key} (all) | {bpd:.1f} | {100 * hit:.1f} | {win_pay:.3f} | {100 * p:.0f}% | "
            f"{s.get('pct_positive_bet_days', 0):.0f}% | {f(sd)} | "
            f"{_n(core.days_needed(sd, 1.0))} | {_n(core.days_needed(sd, 0.25))} |"
        )
    # break-even reference: a fair coin at 51c
    for n in (5, 20, 40):
        p = core.p_positive_day(n, 0.5, 1 / (0.51 + float(core.fee(0.51))) - 1)
        lines.append(
            f"| reference: {n} bets/day, 50% hit at 51c | {n} | 50.0 | - | {100 * p:.0f}% | - | - | - | - |"
        )
    return "\n".join(lines)


def _n(x):
    return "-" if x is None else f"{x:.0f}"


def features_table() -> str:
    E = {e["id"]: e for e in SCREEN["entries"]}
    lines = [
        (
            "| Feature (phase-1 a-cell ridge) | Prior-season validation dMAE vs served (vs A1) [CI vs A1] | Test dMAE "
            "[95% CI], 5 days | Test dBrier | All-window dMAE | Test PnL rule (bets, U) | Control (bets, U) | Rule - "
            "control U, test / all | Helps |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fid, v in RES["features"].items():
        if "test" not in v:
            continue
        mt = E.get(fid, {}).get("metrics", {})
        pv, pi = mt.get("vs_raw_served", {}).get("mae", {}), mt.get("mae", {})
        t, a = v["test"], v["all"]
        dm, db = t["acc"].get("d_mae", {}), t["acc"].get("d_brier", {})
        acc_help = dm.get("point", 0) > 0
        pnl_help = t["pnl"]["diff_daily"]["units"] > 0
        helps = {
            (True, True): "accuracy + PnL vs control",
            (True, False): "accuracy only",
            (False, True): "PnL vs control only",
            (False, False): "neither",
        }[(acc_help, pnl_help)]
        lines.append(
            f"| {fid} | {f(pv.get('point'), 3)} ({f(pi.get('point'), 3)}) {ci(pi.get('ci95'), 3)} | "
            f"{f(dm.get('point'), 3)} {ci(dm.get('ci95'), 3)} | {f(db.get('point'), 4)} | "
            f"{f(a['acc'].get('d_mae', {}).get('point'), 3)} | {t['pnl']['feature']['bets']}, "
            f"{f(t['pnl']['feature']['units_net'])} | {t['pnl']['control']['bets']}, "
            f"{f(t['pnl']['control']['units_net'])} | {f(t['pnl']['diff_daily']['units'])} / "
            f"{f(a['pnl']['diff_daily']['units'])} | {helps} |"
        )
    return "\n".join(lines)


def prior_table() -> str:
    lines = [
        (
            "| Rule (prior seasons, proxy price) | Validation bets | Val net U | Val ROI | Val positive days | Holdout "
            "bets | Hold net U | Hold ROI |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    V, H = PRIOR["windows"]["validation"]["rules"], PRIOR["windows"]["holdout"]["rules"]
    ids = [f"{m}|served|t0|capnone|all" for m in ("spread", "total", "moneyline")]
    ids += [x for x in PRIOR["forced_best_validation"].values() if x]
    ids += [f"{m}|a1|t0|capnone|all" for m in ("spread", "total")] + [
        f"{m}|bc|t0|capnone|all" for m in ("spread", "total")
    ]
    seen = set()
    for rid in ids:
        if rid in seen:
            continue
        seen.add(rid)
        v, h = V[rid]["flat"], H[rid]["flat"]
        lines.append(
            f"| {rid} | {v['bets']} | {f(v['units_net'], 1)} | {f(v.get('roi_pct'), 1)}% | "
            f"{v.get('pct_positive_bet_days', 0):.0f}% of {v['bet_days']} | {h['bets']} | {f(h['units_net'], 1)} | "
            f"{f(h.get('roi_pct'), 1)}% |"
        )
    return "\n".join(lines)


def risk_table() -> str:
    lines = [
        (
            "| Variant on the prior-pick portfolio | Window | Sizing | Bets | Net U | Mean/day | Positive days | "
            "Worst day |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for win, v in RES["risk_controls"].items():
        for k, s in v.items():
            for sz in ("flat", "edge"):
                x = s.get(sz) if "flat" in s else (s if sz == "edge" else None)
                if not x:
                    continue
                lines.append(
                    f"| {k} | {win} | {sz} | {x['bets']} | {f(x['units_net'])} | {f(x.get('mean_daily'))} | "
                    f"{x.get('pct_positive_bet_days', 0):.0f}% | {f(x.get('worst_day'))} |"
                )
    return "\n".join(lines)


def main() -> int:
    parts = [
        "# Generated tables (report.py)\n",
        "## Accuracy\n",
        accuracy_table(),
        "\n## Daily PnL\n",
        *pnl_tables(),
        "\n## Series: PINNED prior_pick:total\n",
        series_table("prior_pick:total"),
        "\n## Series: PINNED dev_pick:total\n",
        series_table("dev_pick:total"),
        "\n## Series: walk-forward portfolio\n",
        series_table("walk_forward:portfolio"),
        "\n## Implied positive-day probability and days needed\n",
        implied_positive_day(),
        "\n## Features\n",
        features_table(),
        "\n## Prior-season proxy\n",
        prior_table(),
        "\n## Risk controls\n",
        risk_table(),
        "\n## Confirm family\n",
        "\n".join(f"- {k}: {v['confirm']}" for k, v in RES["family"].items() if "confirm" in v),
        "\n## Walk-forward choices\n",
        json.dumps(RES["family"]["walk_forward:portfolio"]["chosen_by_day"]),
        "\n## Carry-over\n",
        json.dumps(
            {
                m: {
                    "chosen": CARRY[m]["chosen"]["id"],
                    "val_early_gain": CARRY[m]["chosen"]["validation_early_gain"],
                    "holdout_all_gain": CARRY[m]["chosen"]["holdout_all_gain_PROVISIONAL"],
                    "lam0": CARRY[m]["lam0_bracket"],
                    "rho": CARRY[m]["rho_bracket"],
                }
                for m in ("spread", "total")
            },
            indent=1,
        ),
    ]
    (OUT / "doc_tables.md").write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT / "doc_tables.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
