"""Render result_261128.json as report_261128.md and check a rendered report (quick 261128-64i, T3).

    python nf_report.py render [--result R.json] [--out report.md]
    python nf_report.py --check report.md       no signed three-digit price token, all eight sections present

Percent and cents only: ``assert_no_american_odds`` runs on every rendered report. The report prints EVERYTHING the pinned
rules require (every cell, every threshold, decision counts, the secondary calibrated block, the logged-edge production
cuts, the taker-fee sensitivity, the number of games behind every interval) so that nothing is chosen after the read; it
never picks a headline threshold or cell. Error cells and failed blocks are printed as such (never as a pass).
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
THR_LABEL = {"0.000": "0%", "0.035": "3.5%", "0.050": "5%"}
DECISIONS = ("same", "opp", "pass", "opp_no_price", "no_prediction", "cal_out_of_range")


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * x:.{digits}f}%"


def num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def thr_label(thr: Any) -> str:
    return THR_LABEL.get(str(thr), f"{float(thr) * 100:.1f}%")


def ci(c: Mapping[str, Any] | None, scale: float = 100.0, digits: int = 1) -> str:
    """Interval text with the number of resampled clusters (games, or ET dates) behind it."""
    if not c:
        return "n/a"
    n = c.get("n_clusters")
    if c.get("lo") is None:
        return f"n/a (n={n})" if n is not None else "n/a"
    return f"[{scale * c['lo']:.{digits}f}, {scale * c['hi']:.{digits}f}] (n={n})"


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def bets_row(label: str, s: Mapping[str, Any] | None) -> list[Any]:
    if not s or not s.get("bets"):
        return [label, 0, "-", "-", "-", "-", "-", "-"]
    return [
        label,
        s.get("bets"),
        f"{s.get('W')}-{s.get('L')}-{s.get('P')}",
        pct(s.get("win_rate")),
        num(s.get("pnl"), 2),
        pct(s.get("roi")),
        ci(s.get("roi_ci90_by_game")),
        pct(s.get("roi_with_taker_fee")),
    ]


BET_HEADER = (
    "cell",
    "bets",
    "W-L-P",
    "win rate",
    "PnL (u)",
    "ROI",
    "ROI 90% CI (n = games)",
    "ROI with taker fee (sensitivity)",
)


def accuracy_table(metrics: Mapping[str, Any], subset: str = "all") -> str:
    rows = []
    for name, per in (metrics or {}).items():
        m = (per or {}).get(subset)
        if not m or not m.get("n"):
            continue
        rows.append([name, m["n"], num(m.get("margin_mae")), num(m.get("margin_bias")), num(m.get("total_mae")), num(m.get("total_bias")),
                     pct(m.get("winner_pct")), num(m.get("brier"), 4), num(m.get("log_loss"), 4), num(m.get("calibration_slope")), num(m.get("ece"), 4)])  # fmt: skip
    return table(
        ("source", "n", "margin MAE", "margin bias", "total MAE", "total bias", "winner", "Brier", "log loss", "cal. slope", "ECE"),
        rows,
    )  # fmt: skip


def ok_cells(cells: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    return [(k, c) for k, c in sorted(cells.items()) if not c.get("error")]


def section_1(res: Mapping[str, Any]) -> list[str]:
    errs = res.get("errors") or {}
    leak = res.get("leak_suspect") or {}
    out = [f"## {SECTIONS[0]}", ""]
    if leak.get("leak_suspect"):
        out += [
            "**LEAK-SUSPECT.** The result is suspect until the truncation tests and the timestamp audit re-pass:",
            "",
        ]
        out += [f"- {h}" for h in leak.get("hits", [])] + [""]
    close_ok, spread_ok = leak.get("close_tripwire_evaluated"), leak.get("spread_tripwire_evaluated")
    if not leak:
        out += ["**Tripwires NOT EVALUATED: the result carries no tripwire block.**", ""]
    elif not leak.get("leak_suspect"):
        if close_ok and spread_ok:
            out += [
                "No tripwire hit: the new model's margin MAE is not below the ESPN close's on lined games, and its spread win rate is not above 55% on 200 or more decided bets.",
                "",
            ]
        else:
            missing = [
                n
                for n, v in (("margin MAE vs the ESPN close", close_ok), ("spread win rate", spread_ok))
                if not v
            ]
            out += [
                f"No tripwire hit among the tripwires that could be evaluated; **NOT EVALUATED: {', '.join(missing)}** (block failed or empty; see the errors below). This is not a pass.",
                "",
            ]
    if errs:
        out += (
            ["Errors recorded during the read (blocks that did not complete):", ""]
            + [f"- block failed: {k}: {v}" for k, v in errs.items()]
            + [""]
        )
    pf = res.get("preflight") or {}
    if pf:
        out += [f"Preflight facts at the read: pinned keys {pf.get('pinned_keys')}, still settled-or-present {pf.get('pinned_keys_present_in_ledger')}, no longer settled {pf.get('pinned_keys_no_longer_settled_count')}, rows settled AFTER the pin (out of scope) {pf.get('settled_after_pin_out_of_scope')}.", ""]  # fmt: skip
    return out  # fmt: skip


def section_2(res: Mapping[str, Any]) -> list[str]:
    cells = res.get("cells") or {}
    out = [f"## {SECTIONS[1]}", ""]
    rows = []
    for tier in ("flat", "main"):
        for _key, c in ok_cells(cells):
            if (
                c.get("tier") != tier
                or c.get("market") != "ALL"
                or c.get("provenance") != "ALL"
                or c.get("model") == "ALL_dedup"
            ):
                continue
            p = c.get("production") or {}
            lg, fl = p.get("as_logged_units"), p.get("flat_1u_at_logged_ask")
            if not p.get("rows") or not lg or not fl:
                continue
            rows.append([tier, c["model"], p["rows"], f"{lg['W']}-{lg['L']}-{lg['P']}", pct(lg.get("win_rate")), num(lg.get("pnl"), 1), pct(lg.get("roi")), pct(fl.get("roi")), ci(fl.get("roi_ci90_by_game"))])  # fmt: skip
    out += [
        "Production as logged (units and pnl_units) and the same rows at flat 1 unit at the logged ask, every row of the pinned list:",
        "",
    ]
    out += [table(("tier", "model", "rows", "W-L-P", "win rate", "PnL as logged (u)", "ROI as logged", "ROI flat 1u", "flat ROI 90% CI (n = games)"), rows), ""]  # fmt: skip
    acc = res.get("accuracy") or {}
    for season, block in acc.items():
        if not isinstance(block, dict) or not block.get("over_lean"):
            continue
        ol = block["over_lean"]
        new_p, v52 = ol.get("new_primary") or {}, ol.get("v52_reconstruction") or {}
        out.append(f"- Season {season} over-lean (share of lined games with projected total above the close): new {pct(new_p.get('share_proj_total_above_close'))} (n={new_p.get('n')}), v5.2 reconstruction {pct(v52.get('share_proj_total_above_close'))} (n={v52.get('n')}).")  # fmt: skip
    out += ["", "The records above are the ledger's own; whether the logged probabilities were sharper than the hit rate is answered by the row accuracy table in section 5 (logged model vs new model vs price, same rows). No further claim is made here.", ""]  # fmt: skip
    return out


def section_3(res: Mapping[str, Any]) -> list[str]:
    out = [f"## {SECTIONS[2]}", ""]
    acc = res.get("accuracy") or {}
    sel = res.get("accuracy_2024_selection_set")
    if sel:
        out += [f"### 2024 ({sel.get('label')}; arm {sel.get('arm_id')})", "", accuracy_table({"new (selected arm)": sel.get("new_model"), "plain Elo": sel.get("elo"), "v5.2 walk-forward": sel.get("v52_walk_forward")}), ""]  # fmt: skip
    if not acc:
        out += ["block failed: the 2025 / 2026 accuracy block did not complete" + (f" ({res['errors'].get('accuracy')})" if (res.get("errors") or {}).get("accuracy") else "") + ".", ""]  # fmt: skip
    if acc.get("errors"):
        out += [
            "Accuracy pieces that failed: " + "; ".join(f"{k}: {v}" for k, v in acc["errors"].items()),
            "",
        ]
    if acc.get("replay_audit"):
        out += [f"v5 replay rows kept / skipped as unparseable: {acc['replay_audit']}.", ""]
    for season in acc.get("seasons") or []:
        b = acc.get(str(season))
        if not b:
            continue
        locked = "LOCKED holdout, read once" if season == 2025 else "sealed set, read once"
        out += [f"### {season} ({locked}); {b.get('n_predicted_rows')} games with a stored prediction", ""]
        if b.get("errors"):
            out += ["block failed pieces: " + "; ".join(f"{k}: {v}" for k, v in b["errors"].items()), ""]
        for sub in ("all", "FBS-FBS", "FBS-FCS", "early", "late_FBS-FBS", "lined"):
            out += [f"Subset `{sub}`:", "", accuracy_table(b.get("metrics") or {}, sub), ""]
        if b.get("metrics_common"):
            out += [
                f"Common game set of all sources (n={b.get('common_game_set_size')}):",
                "",
                accuracy_table(b["metrics_common"], "all"),
                "",
            ]
        prow = []
        for name, d in (b.get("paired_new_minus") or {}).items():
            for k in ("margin", "total"):
                x = (d or {}).get(k) or {}
                if x.get("pairs"):
                    prow.append([f"new - {name}", k, x["pairs"], num(x.get("mean_abs_error_diff")), ci(x.get("ci90_by_et_date"), 1, 3), "yes" if x.get("excludes_zero") else "no"])  # fmt: skip
        if prow:
            out += ["Paired absolute error, new minus reference (negative = new more accurate; 90% interval by ET date, n = dates):", "", table(("pair", "target", "games", "mean diff", "90% CI", "excludes 0"), prow), ""]  # fmt: skip
        tw = b.get("tripwire_margin_mae_vs_close")
        if tw:
            out += [f"Tripwire, margin MAE on {tw['n_lined']} lined games: new {num(tw['new'], 4)} vs close {num(tw['close'], 4)} (hit = {tw['hit']}).", ""]  # fmt: skip
        else:
            out += [
                "Tripwire, margin MAE vs the close: NOT EVALUATED for this season (no lined games or a block failed).",
                "",
            ]
    return out


def section_4() -> list[str]:
    out = [f"## {SECTIONS[3]}", ""]
    try:
        abl = read_json(ABLATIONS)
        rows = [[s["step"], s["metric"], s.get("best_candidate"), num(s.get("incumbent_value"), 4), num((s.get("candidates") or [{}])[0].get("value"), 4), num(s.get("threshold"), 3), "kept" if s["kept"] else "dropped"] for s in abl["steps"]]  # fmt: skip
        out += ["Sequential keep/drop steps on the 2024 validation season (a step is kept when it improves the running best by the declared threshold; selection-biased by construction):", "", table(("step", "metric", "best candidate", "incumbent", "candidate", "threshold", "decision"), rows), ""]  # fmt: skip
    except (OSError, KeyError, ValueError) as exc:
        out += [f"(ablation file unreadable: {exc})", ""]
    return out


def detail_tables(cells: Mapping[str, Any], tier: str) -> list[str]:
    """Per cell and threshold: the decision counts, the production cut at the same logged edge, the secondary calibrated block."""
    dec_rows, edge_rows, sec_rows = [], [], []
    for key, c in ok_cells(cells):
        if c.get("tier") != tier:
            continue
        name = f"{c['model']} | {c['market']} | {c['provenance']}"
        for thr, s in (c.get("new_model") or {}).items():
            d = s.get("decisions") or {}
            dec_rows.append([name, thr_label(thr), *[d.get(k, 0) for k in DECISIONS[:5]]])
        for thr, s in (c.get("production_by_logged_edge") or {}).items():
            fl = (s or {}).get("flat_1u_at_logged_ask") or {}
            edge_rows.append([name, thr_label(thr), (s or {}).get("rows", 0), f"{fl.get('W', '-')}-{fl.get('L', '-')}-{fl.get('P', '-')}", pct(fl.get("win_rate")), num(fl.get("pnl"), 2), pct(fl.get("roi")), ci(fl.get("roi_ci90_by_game"))])  # fmt: skip
        sec = (c.get("new_model_secondary_cal_close_anchored") or {}).get("by_threshold") or {}
        for thr, s in sec.items():
            d = s.get("decisions") or {}
            sec_rows.append([name, thr_label(thr), s.get("bets", 0), f"{s.get('W', '-')}-{s.get('L', '-')}-{s.get('P', '-')}", pct(s.get("win_rate")), num(s.get("pnl"), 2), pct(s.get("roi")), ci(s.get("roi_ci90_by_game")), d.get("cal_out_of_range", 0)])  # fmt: skip
    out = [
        f"#### {tier} tier: new-model decision counts per cell and threshold",
        "",
        table(("cell", "thr", *DECISIONS[:5]), dec_rows),
        "",
    ]
    out += [f"#### {tier} tier: production restricted to logged edge >= threshold (flat 1u at the logged ask)", "", table(("cell", "logged edge >=", "rows", "W-L-P", "win rate", "PnL (u)", "ROI", "ROI 90% CI (n = games)"), edge_rows), ""]  # fmt: skip
    out += [f"#### {tier} tier: SECONDARY new model on the close-anchored calibrated probability (`_cal_close_anchored`, only where in the fitted range; equal to raw on spread and moneyline)", "", table(("cell", "thr", "bets", "W-L-P", "win rate", "PnL (u)", "ROI", "ROI 90% CI (n = games)", "out of range (excluded)"), sec_rows), ""]  # fmt: skip
    return out


def section_5(res: Mapping[str, Any]) -> list[str]:
    cells = res.get("cells") or {}
    out = [f"## {SECTIONS[4]}", ""]
    mult = res.get("multiplicity") or {}
    out += [f"Cells examined: {mult.get('cells')} (cells with an error: {mult.get('cells_with_error')}); paired tests: {mult.get('paired_tests')} (pinned family {mult.get('paired_tests_in_headline_family')}); about {mult.get('expected_false_positives_at_10pct')} would exclude zero by chance at a 90% interval. Every result outside the pinned family is exploratory.", ""]  # fmt: skip
    bad = [(k, c.get("error")) for k, c in sorted(cells.items()) if c.get("error")]
    if bad:
        out += ["Cells that failed (block failed):", ""] + [f"- {k}: {e}" for k, e in bad] + [""]
    out += [
        "**Conditioning caveat (read every table below with it).** The new model is scored only on picks production chose to make. On indicative-priced rows (no archived two-sided BBO snapshot) a pick the new model would flip is `opp_no_price` and is excluded, so those cells contain only the picks the new model AGREES with (or passes), and the paired difference there equals minus production's PnL on the picks the new model passes. The pooled `ALL` provenance cells blend these with the BBO cells, where disagreements are scored. Compare across provenance only with this in mind.",
        "",
        "**No minimum-games floor.** The pinned rule has none: a cell with a handful of games can print `distinguishable`. The number of games behind each interval is printed (`n =`) so a reader can judge; the rule is not changed.",
        "",
    ]
    models = sorted({c["model"] for _, c in ok_cells(cells)} - {"ALL", "ALL_dedup", "FAMILY_v4_v5"})
    for tier in ("flat", "main"):
        for market in ("moneyline", "spread", "total", "ALL"):
            rows = []
            for model in (*models, "FAMILY_v4_v5", "ALL", "ALL_dedup"):
                c = cells.get(f"{tier}|{model}|{market}|ALL")
                if not c or c.get("error"):
                    continue
                fl = (c.get("production") or {}).get("flat_1u_at_logged_ask")
                if fl:
                    rows.append(bets_row(f"{model}: production flat 1u", fl))
                for thr, s in (c.get("new_model") or {}).items():
                    rows.append(bets_row(f"{model}: new model thr {thr_label(thr)}", s))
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
        for _key, c in ok_cells(cells):
            if c.get("tier") != tier or c.get("model") != "ALL" or c.get("provenance") == "ALL":
                continue
            rows.append(
                bets_row(
                    f"{c['market']} | {c['provenance']} | production flat",
                    (c.get("production") or {}).get("flat_1u_at_logged_ask"),
                )
            )
            rows.append(
                bets_row(
                    f"{c['market']} | {c['provenance']} | new thr 0%",
                    ((c.get("new_model") or {}).get("0.000")),
                )
            )
        out += [f"{tier} tier:", "", table(BET_HEADER, rows), ""]
    out += ["### Paired difference per pick (new minus production, units per pick, 90% CI by game)", ""]
    rows = []
    for _key, c in ok_cells(cells):
        if c.get("provenance") != "ALL" or c.get("model") == "ALL_dedup":
            continue
        for thr, p in (c.get("paired_new_minus_production") or {}).items():
            if p.get("pairs"):
                n = (p.get("ci90_by_game") or {}).get("n_clusters")
                rows.append([c["tier"], c["model"], c["market"], thr_label(thr), p["pairs"], n, num(p.get("mean_diff_pnl_per_pick")), ci(p.get("ci90_by_game"), 1, 3), "yes" if p.get("distinguishable") else "no", "pinned" if c.get("headline_family") else "exploratory"])  # fmt: skip
    out += [table(("tier", "vs model", "market", "thr", "pairs", "games", "mean diff", "90% CI (n = games)", "distinguishable", "family"), rows), ""]  # fmt: skip
    out += ["### Baselines on the same picks and prices (flat 1 unit; model view ALL)", ""]
    for tier in ("flat", "main"):
        rows = []
        for market in ("moneyline", "spread", "total", "ALL"):
            c = cells.get(f"{tier}|ALL|{market}|ALL")
            if not c or c.get("error"):
                continue
            for name, s in (c.get("baselines") or {}).items():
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
    for _key, c in ok_cells(cells):
        ra = c.get("row_accuracy") or {}
        if c.get("provenance") == "ALL" and c.get("model") != "ALL_dedup" and ra.get("n"):
            rows.append([c["tier"], c["model"], c["market"], ra["n"], pct(ra.get("win_rate")), num(ra["logged_model"]["brier"], 4), num(ra["new_model"]["brier"], 4), num(ra["price"]["brier"], 4), num(ra["logged_model"]["log_loss"], 4), num(ra["new_model"]["log_loss"], 4), num(ra["price"]["log_loss"], 4)])  # fmt: skip
    out += [table(("tier", "model", "market", "n", "win rate", "Brier logged", "Brier new", "Brier price", "log loss logged", "log loss new", "log loss price"), rows), ""]  # fmt: skip
    out += [f"Join audit at the read: {res.get('join_audit')}. Coverage: {res.get('coverage_counts')}. Grade consistency with the frame scores: {res.get('grade_consistency_with_frame_scores')}.", ""]  # fmt: skip
    out += ["### Per-cell detail (every cell, every threshold)", ""]
    for tier in ("flat", "main"):
        out += detail_tables(cells, tier)
    return out


def section_6() -> list[str]:
    q = [
        ("1 FBS-vs-FCS and thin-sample bias", "FBS-FCS and early subset margin bias and MAE, late_FBS-FBS MAE, per season (section 3)"),
        ("2 Cover / over probabilities informative; ML winner and Brier", "winner % and Brier on `all`; row accuracy table (new vs logged vs price) in section 5"),
        ("3 Total distribution and over rate", "total MAE and bias, over-lean share (section 2 bullets)"),
        ("4 FBS-FCS gap trend stable one season ahead", "FBS-FCS bias of the walk-forward model in 2025 and 2026 versus the selection season"),
        ("5 Time-varying home term", "margin bias on `FBS-FBS`; the selected arm dropped M10 (section 4)"),
        ("6 2026 gains hold in earlier seasons", "2024 selection set, 2025 holdout and 2026 side by side (section 3)"),
        ("7 Complete FCS-appended history on early games", "early subset Brier in 2025 and 2026"),
        ("8 v7.1 gains in late FBS-vs-FBS", "late_FBS-FBS subset against the v5.2 reconstruction; v7.1 doc numbers: outputs/ncaaf/ncaaf_forward_accuracy_261127.md"),
    ]  # fmt: skip
    return [f"## {SECTIONS[5]}", "", "Each question of the wave-1 loss report with the numbers that answer it (subset tables above; no verdict is added here):", "", table(("question", "numbers"), q), ""]  # fmt: skip


def section_7(res: Mapping[str, Any]) -> list[str]:
    pf = res.get("preflight") or {}
    cc = res.get("coverage_counts") or {}
    return [
        f"## {SECTIONS[6]}",
        "",
        "- The champion v5.2 has few settled rows: 12 predicted flat rows per market and 4 / 1 / 0 main rows (moneyline / spread / total). Any comparison against it rests on that many picks; most rows are priced by the ESPN consensus slate (indicative), not an executable quote.",
        f"- The pick set is the pin-time set (2,372 settled keys at the pin; {cc.get('mapped', 'n/a')} mapped at the read). Rows settled AFTER the pin are out of scope: {pf.get('settled_after_pin_out_of_scope', 'n/a')} at the read; pinned keys no longer settled: {pf.get('pinned_keys_no_longer_settled_count', 'n/a')}.",
        "- The 2025 / 2026 accuracy rows use the frame's post-game `game_class` and `neutral` labels (schedule facts, not outcomes); the pre-game resolver disagrees with the frame label on 3 games in 2025 and 2 in 2026. The pick rows use the pre-game resolver and, for neutral, the games table else the ledger's own decision-time flag.",
        "- 2026 is design-informed (earlier phases read 2026 outcomes); the 2024 numbers are selection-biased (the arm was chosen on them).",
        "- A pick with no neutral flag in the games table nor in the ledger's own decision-time payload is declined (NO_CALL_NEUTRAL_UNKNOWN); counts per tier and market are in the coverage block.",
        "- Paired differences compare the new model's per-pick PnL with production's at the same price; passes score zero. See the conditioning caveat in section 5.",
        "- Distinguishable means only that the 90% interval excludes zero; there is no minimum-games floor; outside the pinned family it is exploratory.",
        "",
    ]  # fmt: skip


def section_8(res: Mapping[str, Any]) -> list[str]:
    out = [f"## {SECTIONS[7]}", "", "New model vs the champion (v5.2) and vs the v4/v5 family, paired per-pick PnL, 90% CI by game, every threshold shown (none chosen after the read). `games` is the number of games behind the interval; with no minimum-games floor a small cell can print `distinguishable`:", ""]  # fmt: skip
    rows = []
    for key, per in (res.get("verdicts") or {}).items():
        for thr, v in per.items():
            interval = v.get("ci90_by_game")
            text = "n/a" if not interval or interval[0] is None else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
            rows.append(
                [
                    key,
                    thr_label(thr),
                    v.get("pairs"),
                    v.get("n_clusters"),
                    num(v.get("mean_diff")),
                    text,
                    v.get("verdict"),
                ]
            )
    if not rows:
        out += ["block failed or empty: no verdict rows were produced.", ""]
    out += [
        table(("comparison", "thr", "pairs", "games", "mean diff (u/pick)", "90% CI", "verdict"), rows),
        "",
    ]
    return out


def render(res: Mapping[str, Any]) -> str:
    out: list[str] = [
        f"# NCAAF research model vs production: comparison report ({res.get('label', 'READ')})",
        "",
    ]
    for part in (
        section_1(res),
        section_2(res),
        section_3(res),
        section_4(),
        section_5(res),
        section_6(),
        section_7(res),
        section_8(res),
    ):
        out += part
    text = "\n".join(out) + "\n"
    assert_no_american_odds(text)
    return text  # fmt: skip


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
