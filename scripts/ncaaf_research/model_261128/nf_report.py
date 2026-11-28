"""Render result_261128.json as report_261128.md and check a rendered report (quick 261128-64i, T3).

    python nf_report.py render [--result R.json] [--out report.md]
    python nf_report.py --check report.md       no signed three-digit price token, all eight sections present

Percent and cents only: ``assert_no_american_odds`` runs on every rendered report. The report states numbers and the
pinned verdict rule; it never picks a headline threshold or cell after the read.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nf_common import OUT, assert_no_american_odds, read_json

SECTIONS = (
    "1. LEAK-SUSPECT check",
    "2. Why the production models lose",
    "3. Accuracy: 2024 selection set, 2025 holdout, 2026 sealed set",
    "4. What each ablation taught",
    "5. Comparison tables",
    "6. The loss report's eight questions",
    "7. Caveats",
    "8. Per-market verdict",
)
RESULT = OUT / "result_261128.json"
REPORT = OUT / "report_261128.md"
ABLATIONS = OUT / "ablations.json"


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * x:.{digits}f}%"


def num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def ci(c: Mapping[str, Any] | None, scale: float = 100.0, digits: int = 1) -> str:
    if not c or c.get("lo") is None:
        return "n/a"
    return f"[{scale * c['lo']:.{digits}f}, {scale * c['hi']:.{digits}f}]"


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def bets_row(label: str, s: Mapping[str, Any]) -> list[Any]:
    if not s or not s.get("bets"):
        return [label, 0, "-", "-", "-", "-", "-"]
    return [
        label,
        s["bets"],
        f"{s['W']}-{s['L']}-{s['P']}",
        pct(s["win_rate"]),
        num(s["pnl"], 2),
        pct(s["roi"]),
        ci(s.get("roi_ci90_by_game")),
    ]


BET_HEADER = ("cell", "bets", "W-L-P", "win rate", "PnL (u)", "ROI", "ROI 90% CI (by game)")


def accuracy_table(metrics: Mapping[str, Any], subset: str = "all") -> str:
    rows = []
    for name, per in metrics.items():
        m = per.get(subset)
        if not m or not m.get("n"):
            continue
        rows.append([name, m["n"], num(m.get("margin_mae")), num(m.get("margin_bias")), num(m.get("total_mae")), num(m.get("total_bias")),
                     pct(m.get("winner_pct")), num(m.get("brier"), 4), num(m.get("log_loss"), 4), num(m.get("calibration_slope")), num(m.get("ece"), 4)])  # fmt: skip
    return table(
        (
            "source",
            "n",
            "margin MAE",
            "margin bias",
            "total MAE",
            "total bias",
            "winner",
            "Brier",
            "log loss",
            "cal. slope",
            "ECE",
        ),
        rows,
    )


def render(res: Mapping[str, Any]) -> str:
    out: list[str] = [
        f"# NCAAF research model vs production: comparison report ({res.get('label', 'READ')})",
        "",
    ]
    errs = res.get("errors") or {}
    leak = res.get("leak_suspect") or {}
    out += [f"## {SECTIONS[0]}", ""]
    if leak.get("leak_suspect"):
        out += (
            [
                "**LEAK-SUSPECT.** The result is suspect until the truncation tests and the timestamp audit re-pass:",
                "",
            ]
            + [f"- {h}" for h in leak["hits"]]
            + [""]
        )
    else:
        out += [
            "No tripwire hit: the new model's margin MAE is not below the ESPN close's on lined games, and its spread win rate is not above 55% on 200 or more decided bets.",
            "",
        ]
    if errs:
        out += (
            ["Errors recorded during the read (blocks that did not complete):", ""]
            + [f"- {k}: {v}" for k, v in errs.items()]
            + [""]
        )

    # ---- 2
    out += [f"## {SECTIONS[1]}", ""]
    cells = res.get("cells") or {}
    rows = []
    for tier in ("flat", "main"):
        for key, c in sorted(cells.items()):
            if (
                c["tier"] != tier
                or c["market"] != "ALL"
                or c["provenance"] != "ALL"
                or c["model"] in ("ALL_dedup",)
            ):
                continue
            p = c["production"]
            if not p.get("rows"):
                continue
            lg, fl = p["as_logged_units"], p["flat_1u_at_logged_ask"]
            rows.append(
                [
                    tier,
                    c["model"],
                    p["rows"],
                    f"{lg['W']}-{lg['L']}-{lg['P']}",
                    pct(lg["win_rate"]),
                    num(lg["pnl"], 1),
                    pct(lg["roi"]),
                    pct(fl["roi"]),
                    ci(fl.get("roi_ci90_by_game")),
                ]
            )
    out += [
        "Production as logged (units and pnl_units) and the same rows at flat 1 unit at the logged ask, every row of the pinned list:",
        "",
    ]
    out += [
        table(
            (
                "tier",
                "model",
                "rows",
                "W-L-P",
                "win rate",
                "PnL as logged (u)",
                "ROI as logged",
                "ROI flat 1u",
                "flat ROI 90% CI",
            ),
            rows,
        ),
        "",
    ]
    acc = res.get("accuracy") or {}
    for season, block in acc.items():
        if not isinstance(block, dict) or "over_lean" not in block:
            continue
        ol = block["over_lean"]
        out.append(
            f"- Season {season} over-lean (share of lined games with projected total above the close): new {pct(ol['new_primary'].get('share_proj_total_above_close'))} (n={ol['new_primary'].get('n')}), v5.2 reconstruction {pct(ol['v52_reconstruction'].get('share_proj_total_above_close'))} (n={ol['v52_reconstruction'].get('n')})."
        )
    out += [
        "",
        "The records above are the ledger's own; whether the logged probabilities were sharper than the hit rate is answered by the row accuracy table in section 5 (logged model vs new model vs price, same rows). No further claim is made here.",
        "",
    ]

    # ---- 3
    out += [f"## {SECTIONS[2]}", ""]
    sel = res.get("accuracy_2024_selection_set")
    if sel:
        out += [
            f"### 2024 ({sel['label']}; arm {sel['arm_id']})",
            "",
            accuracy_table(
                {
                    "new (selected arm)": sel["new_model"],
                    "plain Elo": sel["elo"],
                    "v5.2 walk-forward": sel["v52_walk_forward"],
                }
            ),
            "",
        ]
    for season in acc.get("seasons") or []:
        b = acc.get(str(season))
        if not b:
            continue
        locked = "LOCKED holdout, read once" if season == 2025 else "sealed set, read once"
        out += [f"### {season} ({locked}); {b['n_predicted_rows']} games with a stored prediction", ""]
        for sub in ("all", "FBS-FBS", "FBS-FCS", "early", "late_FBS-FBS", "lined"):
            t = accuracy_table(b["metrics"], sub)
            out += [f"Subset `{sub}`:", "", t, ""]
        if b.get("metrics_common"):
            out += [
                f"Common game set of all sources (n={b['common_game_set_size']}):",
                "",
                accuracy_table(b["metrics_common"], "all"),
                "",
            ]
        pr = b.get("paired_new_minus", {})
        prow = []
        for name, d in pr.items():
            for k in ("margin", "total"):
                x = d.get(k, {})
                if x.get("pairs"):
                    prow.append(
                        [
                            f"new - {name}",
                            k,
                            x["pairs"],
                            num(x["mean_abs_error_diff"]),
                            ci(x["ci90_by_et_date"], 1, 3),
                            "yes" if x["excludes_zero"] else "no",
                        ]
                    )
        if prow:
            out += [
                "Paired absolute error, new minus reference (negative = new more accurate; 90% interval by ET date):",
                "",
                table(("pair", "target", "games", "mean diff", "90% CI", "excludes 0"), prow),
                "",
            ]
        tw = b.get("tripwire_margin_mae_vs_close")
        if tw:
            out += [
                f"Tripwire, margin MAE on {tw['n_lined']} lined games: new {num(tw['new'], 4)} vs close {num(tw['close'], 4)} (hit = {tw['hit']}).",
                "",
            ]

    # ---- 4
    out += [f"## {SECTIONS[3]}", ""]
    try:
        abl = read_json(ABLATIONS)
        rows = [
            [
                s["step"],
                s["metric"],
                s.get("best_candidate"),
                num(s.get("incumbent_value"), 4),
                num((s.get("candidates") or [{}])[0].get("value"), 4),
                num(s.get("threshold"), 3),
                "kept" if s["kept"] else "dropped",
            ]
            for s in abl["steps"]
        ]
        out += [
            "Sequential keep/drop steps on the 2024 validation season (a step is kept when it improves the running best by the declared threshold; selection-biased by construction):",
            "",
            table(
                ("step", "metric", "best candidate", "incumbent", "candidate", "threshold", "decision"), rows
            ),
            "",
        ]
    except (OSError, KeyError, ValueError) as exc:
        out += [f"(ablation file unreadable: {exc})", ""]

    # ---- 5
    out += [f"## {SECTIONS[4]}", ""]
    mult = res.get("multiplicity") or {}
    out += [
        f"Cells examined: {mult.get('cells')}; paired tests: {mult.get('paired_tests')} (pinned family {mult.get('paired_tests_in_headline_family')}); about {mult.get('expected_false_positives_at_10pct')} would exclude zero by chance at a 90% interval. Every result outside the pinned family is exploratory.",
        "",
    ]
    for tier in ("flat", "main"):
        for market in ("moneyline", "spread", "total", "ALL"):
            rows = []
            for model in (
                *sorted({c["model"] for c in cells.values()} - {"ALL", "ALL_dedup", "FAMILY_v4_v5"}),
                "FAMILY_v4_v5",
                "ALL",
                "ALL_dedup",
            ):
                c = cells.get(f"{tier}|{model}|{market}|ALL")
                if not c:
                    continue
                fl = c["production"].get("flat_1u_at_logged_ask")
                if fl:
                    rows.append(bets_row(f"{model}: production flat 1u", fl))
                for thr, s in c["new_model"].items():
                    rows.append(bets_row(f"{model}: new model thr {float(thr) * 100:.1f}%", s))
            if rows:
                out += [
                    f"### {tier} tier, {market}, all price provenance pooled (rows as logged)",
                    "",
                    table(BET_HEADER, rows),
                    "",
                ]
    out += ["### By price provenance (model view ALL)", ""]
    for tier in ("flat", "main"):
        rows = []
        for key, c in sorted(cells.items()):
            if c["tier"] != tier or c["model"] != "ALL" or c["provenance"] == "ALL":
                continue
            fl = c["production"].get("flat_1u_at_logged_ask")
            rows.append(bets_row(f"{c['market']} | {c['provenance']} | production flat", fl))
            rows.append(bets_row(f"{c['market']} | {c['provenance']} | new thr 0%", c["new_model"]["0.000"]))
        out += [f"{tier} tier:", "", table(BET_HEADER, rows), ""]
    out += ["### Paired difference per pick (new minus production, units per pick, 90% CI by game)", ""]
    rows = []
    for key, c in sorted(cells.items()):
        if c["provenance"] != "ALL" or c["model"] in ("ALL_dedup",):
            continue
        for thr, p in c["paired_new_minus_production"].items():
            if p.get("pairs"):
                rows.append(
                    [
                        c["tier"],
                        c["model"],
                        c["market"],
                        f"{float(thr) * 100:.1f}%",
                        p["pairs"],
                        num(p["mean_diff_pnl_per_pick"]),
                        ci(p.get("ci90_by_game"), 1, 3),
                        "yes" if p.get("distinguishable") else "no",
                        "pinned" if c["headline_family"] else "exploratory",
                    ]
                )
    out += [
        table(
            (
                "tier",
                "vs model",
                "market",
                "thr",
                "pairs",
                "mean diff",
                "90% CI",
                "distinguishable",
                "family",
            ),
            rows,
        ),
        "",
    ]
    out += ["### Baselines on the same picks and prices (flat 1 unit; model view ALL)", ""]
    for tier in ("flat", "main"):
        rows = []
        for market in ("moneyline", "spread", "total", "ALL"):
            c = cells.get(f"{tier}|ALL|{market}|ALL")
            if not c:
                continue
            for name, s in c["baselines"].items():
                rows.append(
                    bets_row(
                        f"{market} | {name} (excluded no price {s.get('excluded_no_executable_price')})", s
                    )
                )
        out += [f"{tier} tier:", "", table(BET_HEADER, rows), ""]
    out += [
        "### Row accuracy on the new model's scored rows (pushes excluded): logged model vs new model vs price",
        "",
    ]
    rows = []
    for key, c in sorted(cells.items()):
        ra = c["row_accuracy"]
        if c["provenance"] == "ALL" and c["model"] not in ("ALL_dedup",) and ra.get("n"):
            rows.append(
                [
                    c["tier"],
                    c["model"],
                    c["market"],
                    ra["n"],
                    pct(ra["win_rate"]),
                    num(ra["logged_model"]["brier"], 4),
                    num(ra["new_model"]["brier"], 4),
                    num(ra["price"]["brier"], 4),
                    num(ra["logged_model"]["log_loss"], 4),
                    num(ra["new_model"]["log_loss"], 4),
                    num(ra["price"]["log_loss"], 4),
                ]
            )
    out += [
        table(
            (
                "tier",
                "model",
                "market",
                "n",
                "win rate",
                "Brier logged",
                "Brier new",
                "Brier price",
                "log loss logged",
                "log loss new",
                "log loss price",
            ),
            rows,
        ),
        "",
    ]
    jc = res.get("join_audit")
    cov = res.get("coverage_counts") or {}
    out += [
        f"Join audit at the read: {jc}. Coverage: {cov}. Grade consistency with the frame scores: {res.get('grade_consistency_with_frame_scores')}.",
        "",
    ]

    # ---- 6
    out += [
        f"## {SECTIONS[5]}",
        "",
        "Each question of the wave-1 loss report with the numbers that answer it (subset tables above; no verdict is added here):",
        "",
    ]
    q = [
        (
            "1 FBS-vs-FCS and thin-sample bias",
            "FBS-FCS and early subset margin bias and MAE, late_FBS-FBS MAE, per season (section 3)",
        ),
        (
            "2 Cover / over probabilities informative; ML winner and Brier",
            "winner % and Brier on `all`; row accuracy table (new vs logged vs price) in section 5",
        ),
        ("3 Total distribution and over rate", "total MAE and bias, over-lean share (section 2 bullets)"),
        (
            "4 FBS-FCS gap trend stable one season ahead",
            "FBS-FCS bias of the walk-forward model in 2025 and 2026 versus the selection season",
        ),
        ("5 Time-varying home term", "margin bias on `FBS-FBS`; the selected arm dropped M10 (section 4)"),
        (
            "6 2026 gains hold in earlier seasons",
            "2024 selection set, 2025 holdout and 2026 side by side (section 3)",
        ),
        ("7 Complete FCS-appended history on early games", "early subset Brier in 2025 and 2026"),
        (
            "8 v7.1 gains in late FBS-vs-FBS",
            "late_FBS-FBS subset against the v5.2 reconstruction; v7.1 doc numbers: outputs/ncaaf/ncaaf_forward_accuracy_261127.md",
        ),
    ]
    out += [table(("question", "numbers"), q), ""]

    # ---- 7
    out += [
        f"## {SECTIONS[6]}",
        "",
        "- The champion v5.2 has few settled flat rows per market; most rows are priced by the ESPN consensus slate (indicative), not an executable quote.",
        "- A pick with no neutral flag in the games table nor in the ledger's own decision-time payload is declined (NO_CALL_NEUTRAL_UNKNOWN); counts per tier and market are in the coverage block.",
        "- 2026 is design-informed (earlier phases read 2026 outcomes); the 2024 numbers are selection-biased.",
        "- Paired differences compare the new model's per-pick PnL with production's at the same price; passes score zero.",
        "- Distinguishable means only that the 90% interval excludes zero; outside the pinned family it is exploratory.",
        "",
    ]

    # ---- 8
    out += [
        f"## {SECTIONS[7]}",
        "",
        "New model vs the champion (v5.2) and vs the v4/v5 family, paired per-pick PnL, 90% CI by game, every threshold shown (none chosen after the read):",
        "",
    ]
    rows = []
    for key, per in (res.get("verdicts") or {}).items():
        for thr, v in per.items():
            rows.append(
                [
                    key,
                    f"{float(thr) * 100:.1f}%",
                    v["pairs"],
                    num(v["mean_diff"]),
                    "n/a"
                    if v["ci90_by_game"] is None or v["ci90_by_game"][0] is None
                    else f"[{v['ci90_by_game'][0]:.3f}, {v['ci90_by_game'][1]:.3f}]",
                    v["verdict"],
                ]
            )
    out += [table(("comparison", "thr", "pairs", "mean diff (u/pick)", "90% CI", "verdict"), rows), ""]
    text = "\n".join(out) + "\n"
    assert_no_american_odds(text)
    return text


def check(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    fails = []
    try:
        assert_no_american_odds(text)
    except Exception as exc:  # noqa: BLE001
        fails.append(f"american odds token: {exc}")
    for s in SECTIONS:
        if f"## {s}" not in text:
            fails.append(f"missing section {s!r}")
    return fails


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", default=None)
    sub = ap.add_subparsers(dest="cmd")
    rp = sub.add_parser("render")
    rp.add_argument("--result", default=str(RESULT))
    rp.add_argument("--out", default=str(REPORT))
    args = ap.parse_args(argv)
    if args.check:
        fails = check(Path(args.check))
        print(json.dumps({"ok": not fails, "failures": fails}, indent=1))
        return 0 if not fails else 1
    if args.cmd == "render":
        Path(args.out).write_text(render(read_json(Path(args.result))), encoding="utf-8", newline="\n")
        print("report written", args.out)
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
