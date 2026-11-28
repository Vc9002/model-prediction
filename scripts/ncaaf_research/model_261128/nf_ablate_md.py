"""Readable ablations.md from ablations.json (quick 261128-64i, T2 part b-1). Rendering only: no model code."""

from __future__ import annotations

from typing import Any


def _f(v: Any, d: int = 3, sign: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _pct(v: Any, d: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{d}f}%"


def _arm_row(a: dict[str, Any], decision: str) -> str:
    m = a["metrics"]
    al, fc, ea, la = m["all"], m["FBS-FCS"], m["early"], m["late_FBS-FBS"]
    return (
        f"| {a['arm']} | {_f(al['margin_mae'])} | {_f(al['margin_bias'], 2, True)} | {_f(al['total_mae'])} | "
        f"{_f(al['total_bias'], 2, True)} | {_pct(al['winner_pct'])} | {_f(al['brier'], 4)} | {_f(al['log_loss'], 4)} | "
        f"{_f(al['calibration_slope'], 2)} | {_f(al['ece'], 3)} | {_f(fc['margin_bias'], 2, True)} | "
        f"{_f(ea['margin_mae'], 2)} | {_f(la['margin_mae'], 2)} | {decision} |"
    )


HEADER = (
    "| arm | margin MAE | margin bias | total MAE | total bias | winner | Brier | log loss | cal slope | ECE | "
    "FBS-FCS bias | early MAE | late FBS-FBS MAE | decision |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def render(r: dict[str, Any]) -> str:
    out: list[str] = []
    w = out.append
    w("# NCAAF research model: ablations on 2024 validation (quick 261128-64i, T2 part b-1)\n")
    w(
        "Fit 2017-2023 (2016 burn-in), selection on 2024 only; 2025 and 2026 were never read. Margins are home minus away,"
    )
    w("errors are actual minus projected. The ESPN close is a reference row only.\n")
    t = r["tripwire"]
    if t["leak_suspect"]:
        w(
            "**LEAK-SUSPECT: the selected model's lined margin MAE is below the close's. No selection is final.**\n"
        )
    w(
        f"Tripwire: selected lined margin MAE {_f(t['lined_margin_mae_model'])} vs close {_f(t['lined_margin_mae_close'])} "
        f"(leak suspect: {t['leak_suspect']}).\n"
    )
    mu = r["multiplicity"]
    w(
        f"Multiplicity: {mu['total_arms_examined']} arms examined ({mu['structural_arm_evaluations']} structural, "
        f"{mu['calibrator_kind_evaluations']} calibrator-kind candidates); not counted: {', '.join(mu['not_counted'])}.\n"
    )
    w("## Arm table (2024, n = 919 evaluation-universe games)\n")
    w(HEADER)
    arms = r["arms"]
    decisions: dict[str, str] = {"B0": "anchor"}
    for s in r["steps"]:
        for c in s["candidates"]:
            tag = "kept" if (s["kept"] and c["arm"] == s["best_candidate"]) else "dropped"
            decisions[c["arm"]] = f"{s['step']} {tag} ({_f(c['improvement_vs_incumbent'], 4, True)})"
    for aid, a in arms.items():
        w(_arm_row(a, decisions.get(aid, "")))
    w("")
    w("## Steps (fixed order, each against the running best)\n")
    w("| step | metric | threshold | incumbent | incumbent value | best candidate | improvement | decision |")
    w("|---|---|---|---|---|---|---|---|")
    for s in r["steps"]:
        best = next(c for c in s["candidates"] if c["arm"] == s["best_candidate"])
        w(
            f"| {s['step']} | {s['metric']} | {s['threshold']} | {s['incumbent_before']} | {_f(s['incumbent_value'], 4)} | "
            f"{s['best_candidate']} | {_f(best['improvement_vs_incumbent'], 4, True)} | {'KEEP' if s['kept'] else 'drop'} |"
        )
    w("")
    sel = r["selected"]
    w("## Selected configuration\n")
    w(
        f"Running best after all steps: `{sel['arm_id']}`. Kept steps: {', '.join(sel['kept_steps']) or 'none'}; "
        f"dropped: {', '.join(sel['dropped_steps'])}.\n"
    )
    w(f"Changes from B0: `{sel['changes_from_B0']}`\n")
    w("Rating config: `" + str(sel["rating_config"]) + "`\n")
    w("Model config: `" + str(sel["model_config"]) + "`\n")
    w("Calibrators: " + ", ".join(f"{k}: {v['kind']}" for k, v in sel["calibrators"].items()) + "\n")
    w("## D3 calibration (2024, week-fold cross-fitted)\n")
    w(
        "| head | n | chosen | cross-fit LL none / platt / beta / isotonic | before slope (se) / ECE | after (out-of-fold) slope (se) / ECE |"
    )
    w("|---|---|---|---|---|---|")
    for name, d in r["d3"].items():
        cf = d["selection"]["cross_fit_log_loss"]
        b, a = d["before"], d["after_out_of_fold"]
        w(
            f"| {name} | {d['n']} | {d['chosen']} | "
            + " / ".join(_f(cf[k], 4) for k in ("none", "platt", "beta", "isotonic"))
            + f" | {_f(b['slope'], 2)} ({_f(b['slope_se'], 2)}) / {_f(b['ece'], 3)} | "
            f"{_f(a['slope'], 2)} ({_f(a['slope_se'], 2)}) / {_f(a['ece'], 3)} |"
        )
    w("")
    ref = r["references"]
    w("## References on identical rows (2024)\n")
    for kind in ("margin", "total"):
        blk = ref[f"identical_rows_{kind}"]
        w(f"{kind} MAE, n = {blk['n']} (games with a v5 replay row and an ESPN {kind} line):\n")
        w("| source | MAE | bias |")
        w("|---|---|---|")
        for k, v in blk.items():
            if k != "n":
                w(f"| {k} | {_f(v['mae'])} | {_f(v['bias'], 2, True)} |")
        w("")
    w("## Questions answerable on 2024\n")
    q = r["questions"]
    w("### Q1 FBS-vs-FCS and early-game bias with and without the FCS block\n")
    w("| config | FBS-FCS n | bias | MAE | early bias | early MAE | late FBS-FBS MAE |")
    w("|---|---|---|---|---|---|---|")
    for name, v in q["Q1_fcs_and_early_bias_with_and_without_fcs_block"].items():
        w(
            f"| {name} | {v['FBS-FCS']['n']} | {_f(v['FBS-FCS']['margin_bias'], 2, True)} | {_f(v['FBS-FCS']['margin_mae'], 2)} | "
            f"{_f(v['early']['margin_bias'], 2, True)} | {_f(v['early']['margin_mae'], 2)} | {_f(v['late_FBS-FBS']['margin_mae'], 2)} |"
        )
    w("\n### Q3 total lean (model over-lean vs the close total, 2024)\n")
    w(
        "| config | n | model over-lean share | realised over share (non-push) | model total MAE | close total MAE | model minus close mean |"
    )
    w("|---|---|---|---|---|---|---|")
    for name, v in q["Q3_total_lean"].items():
        lt = v["vs_close_total"]
        w(
            f"| {name} | {lt['n']} | {_pct(lt['model_over_lean_share'])} | {_pct(lt['realised_over_share_nonpush'])} | "
            f"{_f(lt['model_mae'])} | {_f(lt['close_mae'])} | {_f(lt['model_minus_close_mean'], 2, True)} |"
        )
    w("\nTotal bias (actual minus projected) by projected-total tier:\n")
    w("| config | tier | n | bias | MAE |")
    w("|---|---|---|---|---|")
    for name, blk in q["Q3_total_lean"].items():
        for tier, v in blk["tiers"].items():
            w(f"| {name} | {tier} | {v['n']} | {_f(v.get('bias'), 2, True)} | {_f(v.get('mae'), 2)} |")
    w("\n### Q4 one-season-ahead FBS-FCS gap (fit <= s-1, score s): FBS-FCS bias / MAE (n)\n")
    w("| config | 2021 | 2022 | 2023 | 2024 |")
    w("|---|---|---|---|---|")
    for name, per in q["Q4_one_season_ahead_fbs_fcs"].items():
        cells = []
        for s in ("2021", "2022", "2023", "2024"):
            c = per[s]["FBS-FCS"]
            cells.append(f"{_f(c['bias'], 2, True)} / {_f(c['mae'], 2)} ({c['n']})")
        w(f"| {name} | " + " | ".join(cells) + " |")
    w("\n### Q5 home edge by season (non-neutral FBS-FBS)\n")
    w(
        "| season | n | empirical home margin | selected: mean residual | selected: adaptive home term | M10 variant: mean residual | M10 mean adaptive term |"
    )
    w("|---|---|---|---|---|---|---|")
    m10 = q["Q5_home_edge_by_season_M10"]
    for s, v in q["Q5_home_edge_by_season_selected"].items():
        v2 = m10.get(s, {})
        flag = "" if not v["in_fit"] else " (in fit)"
        w(
            f"| {s}{flag} | {v['n']} | {_f(v['empirical_home_margin'], 2)} | {_f(v['mean_residual_actual_minus_projected'], 2, True)} | "
            f"{_f(v['mean_adaptive_home_term'], 2, True)} | {_f(v2.get('mean_residual_actual_minus_projected'), 2, True)} | "
            f"{_f(v2.get('mean_adaptive_home_term'), 2, True)} |"
        )
    w("\n### Q7 FCS-FCS games as rating inputs (M11 excludes them)\n")
    q7 = q["Q7_fcs_fcs_excluded_vs_incumbent"]
    w(
        f"M11 FBS-FCS bias {_f(q7['M11']['FBS-FCS']['margin_bias'], 2, True)} MAE {_f(q7['M11']['FBS-FCS']['margin_mae'], 2)}; "
        f"early MAE {_f(q7['M11']['early']['margin_mae'], 2)} vs incumbent ({q7['incumbent_before_M11']['arm']}) FBS-FCS bias "
        f"{_f(q7['incumbent_before_M11']['FBS-FCS']['margin_bias'], 2, True)} MAE {_f(q7['incumbent_before_M11']['FBS-FCS']['margin_mae'], 2)}; "
        f"early MAE {_f(q7['incumbent_before_M11']['early']['margin_mae'], 2)}.\n"
    )
    w("## Prior verdicts (wave-1 inventory) next to the arms that re-test them\n")
    w("| arm / step | inventory item | prior verdict |")
    w("|---|---|---|")
    for k, v in r["prior_verdicts"].items():
        w(f"| {k} | {v['inventory_item']} | {v['verdict']} |")
    w("")
    w("## Variants (labelled, never primary)\n")
    v2 = r["variants"]["V2_fit_without_2020"]["arm"]["metrics"]["all"]
    w(
        f"V2 (fit without 2020): margin MAE {_f(v2['margin_mae'])}, total MAE {_f(v2['total_mae'])}, log loss {_f(v2['log_loss'], 4)}."
    )
    w("V1 (CFBD priors): " + str(r["variants"]["V1_cfbd_priors"]) + "\n")
    return "\n".join(out) + "\n"
