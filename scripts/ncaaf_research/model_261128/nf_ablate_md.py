"""Readable ablations.md from ablations.json (quick 261128-64i, T2 part b-1). Rendering only: no model code."""

from __future__ import annotations

from typing import Any


def _f(v: Any, d: int = 3, sign: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _pct(v: Any, d: int = 1) -> str:
    return "n/a" if v is None else f"{100 * v:.{d}f}%"


def _sd(d: dict[str, Any]) -> str:
    """A dict as text with sorted keys (JSON key order must not change the rendering)."""
    return str(dict(sorted(d.items())))


def _ordered(d: dict[str, Any], first: list[str]) -> list[tuple[str, Any]]:
    """Items with the listed keys first, in that order, then the rest sorted: the text must not depend on JSON key order."""
    head = [(k, d[k]) for k in first if k in d]
    return head + sorted(((k, v) for k, v in d.items() if k not in first), key=lambda kv: kv[0])


def _step_order(r: dict[str, Any]) -> list[str]:
    return list(r["declared"]["order"])


_SELECTED_Q3 = "L1_median_total_head_T3"  # the Q3 row of the selected total head
_Q3_ORDER = ["B0", "L2_total_head_running_best_before_T3", "L1_median_total_head_T3"]


def _prior_key(name: str, order: list[str]) -> tuple[int, str]:
    step = name.split("_")[0]
    return (order.index(step) if step in order else len(order), name)


def _tier_key(name: str) -> int:
    """Projected-total tiers in ascending order ("<45", "45-52", ..., "66+") whatever the JSON key order is."""
    return -1 if name.startswith("<") else int(name.split("-")[0].rstrip("+"))


def _lab(name: str) -> str:
    """Rows of the selected configuration carry the selection-bias label."""
    return f"{name} (SELECTION-BIASED)" if name.startswith("selected") or name == _SELECTED_Q3 else name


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
        f"Tripwire (selected model, SELECTION-BIASED): lined margin MAE {_f(t['lined_margin_mae_model'])} vs close {_f(t['lined_margin_mae_close'])} "
        f"(leak suspect: {t['leak_suspect']}).\n"
    )
    sb = r["selection_bias"]
    w(f"**{sb['label']}.** {sb['text']}\n")
    pol = r["selected"]["probability_policy"]
    w(
        f"**Probability policy.** Primary: {pol['primary']}. Secondary: {pol['secondary']}. Moneyline calibrator: {pol['moneyline_calibrator']}.\n"
    )
    bad = [
        (n, d)
        for n, d in _ordered(r["d3"], ["ml", "cover", "over"])
        if d.get("strict_rejected")
        or (d["chosen"] != "none" and not d["chosen_beats_constant"])
        or not d["raw_beats_constant"]
    ]
    if bad:
        w(
            "**D3 strict sanity check.** Cross-fitted log loss against two no-model baselines: the cross-fitted base "
            "rate and a flat 0.5 (ln 2). A calibration map must beat both; one that does not is REJECTED and the head "
            "keeps the raw probability (`none`), never the next-best kind. Raw probabilities that lose to a baseline "
            "are flagged too:\n"
        )
        for n, d in bad:
            cf = d["selection"]["cross_fit_log_loss"]
            const = d["selection"]["constant_cross_fit_log_loss"]
            rc = d["raw_baseline_check"]

            def verdict(c: dict[str, bool]) -> str:
                return (
                    f"vs cross-fit base rate {'beats' if c['beats_cross_fit_constant'] else 'LOSES'}, "
                    f"vs ln 2 {'beats' if c['beats_ln2'] else 'LOSES'}"
                )

            rej = d.get("strict_rejected")
            line = (
                f"- {n}: base rate (cross-fit) {_f(const, 4)}, ln 2 {_f(d['selection']['ln2'], 4)}; "
                f"raw {_f(cf['none'], 4)} ({verdict(rc)})"
            )
            if rej:
                line += (
                    f"; REJECTED `{rej['kind']}` {_f(rej['cross_fit_log_loss'], 4)} "
                    f"({verdict(rej)}"
                    + (f"; bound hits: {'; '.join(rej['bound_hits'])}" if rej["bound_hits"] else "")
                    + f") -> chosen `{d['chosen']}`"
                )
            else:
                line += f"; chosen `{d['chosen']}` {_f(cf[d['chosen']], 4)} ({verdict(d['chosen_baseline_check'])})"
                if d["calibrator_bound_hits"]:
                    line += f"; bound hits: {'; '.join(d['calibrator_bound_hits'])}"
            w(line + ".")
        w("")
    mu = r["multiplicity"]
    w(
        f"Multiplicity: {mu['total_arms_examined']} arms examined ({mu['structural_arm_evaluations']} structural, "
        f"{mu['calibrator_kind_evaluations']} calibrator-kind candidates). Not counted (the 2024 items below were looked at "
        "before the arms ran):\n"
    )
    for item in mu["not_counted"]:
        w(f"- {item}")
    w("")
    w("## Arm table (2024, n = 919 evaluation-universe games)\n")
    w(HEADER)
    arms = r["arms"]
    decisions: dict[str, str] = {"B0": "anchor"}
    for s in r["steps"]:
        for c in s["candidates"]:
            tag = "kept" if (s["kept"] and c["arm"] == s["best_candidate"]) else "dropped"
            decisions[c["arm"]] = f"{s['step']} {tag} ({_f(c['improvement_vs_incumbent'], 4, True)})"
    decisions[r["selected"]["arm_id"]] += " [SELECTION-BIASED: the selected model]"
    for aid, a in _ordered(arms, ["B0", *[c["arm"] for s in r["steps"] for c in s["candidates"]]]):
        w(_arm_row(a, decisions.get(aid, "")))
    w("")
    w("## Paired standard errors of the step gains (2024, same 919 rows)\n")
    pg = r["paired_gains"]
    w(
        f"Gain = mean over games of (|error| before - |error| after); SE of the paired differences; seeded game-level bootstrap "
        f"95% interval ({pg['bootstrap_resamples']} resamples, seed {pg['seed']}). Games within a week are correlated and 34 arms were "
        "examined, so these are optimistic about precision. They do not change any keep decision (the rule was pinned).\n"
    )
    w("| step | metric | before | after | kept | gain | SE | z | bootstrap 95% | games better / worse |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for sid, v in _ordered(pg["steps"], _step_order(r)):
        lo, hi = v["bootstrap_ci95"]
        w(
            f"| {sid} | {v['metric']} | {v['incumbent']} | {v['best_candidate']} | {'KEEP' if v['kept'] else 'drop'} | "
            f"{_f(v['gain'], 4, True)} | {_f(v['se'], 4)} | {_f(v['z'], 2, True)} | [{_f(lo, 3, True)}, {_f(hi, 3, True)}] | "
            f"{_pct(v['share_games_improved'], 0)} / {_pct(v['share_games_worse'], 0)} |"
        )
    for name, v in _ordered(pg["cumulative"], ["margin_mae_B0_to_selected", "total_mae_B0_to_selected"]):
        lo, hi = v["bootstrap_ci95"]
        w(
            f"| cumulative | {name} | B0 | selected (SELECTION-BIASED) | | {_f(v['gain'], 4, True)} | {_f(v['se'], 4)} | "
            f"{_f(v['z'], 2, True)} | [{_f(lo, 3, True)}, {_f(hi, 3, True)}] | "
            f"{_pct(v['share_games_improved'], 0)} / {_pct(v['share_games_worse'], 0)} |"
        )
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
    w(f"Changes from B0: `{_sd(sel['changes_from_B0'])}`\n")
    w("Rating config: `" + _sd(sel["rating_config"]) + "`\n")
    w("Model config: `" + _sd(sel["model_config"]) + "`\n")
    w(
        "Calibrators (secondary, labelled `calibrated_close_anchored`): "
        + ", ".join(f"{k}: {v['kind']}" for k, v in _ordered(sel["calibrators"], ["ml", "cover", "over"]))
        + "\n"
    )
    w(
        "## D3 calibration (2024, week-fold cross-fitted; SELECTION-BIASED: chosen and fitted on the same rows)\n"
    )
    w(
        "| head | n | chosen | cross-fit LL none / platt / beta / isotonic | cross-fit constant LL | chosen beats both baselines | fit range of raw p | bound hits | before slope (se) / ECE | after (out-of-fold) slope (se) / ECE |"
    )
    w("|---|---|---|---|---|---|---|---|---|---|")
    for name, d in _ordered(r["d3"], ["ml", "cover", "over"]):
        cf = d["selection"]["cross_fit_log_loss"]
        b, a = d["before"], d["after_out_of_fold"]
        fr = d["calibrator"].get("fit_range")
        w(
            f"| {name} | {d['n']} | {d['chosen']} | "
            + " / ".join(_f(cf[k], 4) for k in ("none", "platt", "beta", "isotonic"))
            + f" | {_f(d['selection']['constant_cross_fit_log_loss'], 4)} | {d['chosen_beats_constant']} | "
            + ("n/a" if fr is None else f"[{_f(fr[0], 3)}, {_f(fr[1], 3)}]")
            + f" | {'; '.join(d['calibrator_bound_hits']) or 'none'} | "
            f"{_f(b['slope'], 2)} ({_f(b['slope_se'], 2)}) / {_f(b['ece'], 3)} | "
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
        for k, v in _ordered(blk, ["selected", "B0", "elo", "v5.2_walk_forward", "espn_close"]):
            if k != "n":
                label = "selected (SELECTION-BIASED)" if k == "selected" else k
                w(f"| {label} | {_f(v['mae'])} | {_f(v['bias'], 2, True)} |")
        w("")
    w("## Questions answerable on 2024\n")
    q = r["questions"]
    w("### Q1 FBS-vs-FCS and early-game bias with and without the FCS block\n")
    w("| config | FBS-FCS n | bias | MAE | early bias | early MAE | late FBS-FBS MAE |")
    w("|---|---|---|---|---|---|---|")
    for name, v in _ordered(
        q["Q1_fcs_and_early_bias_with_and_without_fcs_block"],
        ["B0", "incumbent_before_M8", "M8_fcs_block_k1", "M8_fcs_block_k2", "selected"],
    ):
        w(
            f"| {_lab(name)} | {v['FBS-FCS']['n']} | {_f(v['FBS-FCS']['margin_bias'], 2, True)} | {_f(v['FBS-FCS']['margin_mae'], 2)} | "
            f"{_f(v['early']['margin_bias'], 2, True)} | {_f(v['early']['margin_mae'], 2)} | {_f(v['late_FBS-FBS']['margin_mae'], 2)} |"
        )
    w("\n### Q3 total lean (model over-lean vs the close total, 2024)\n")
    w(
        "| config | n | model over-lean share | realised over share (non-push) | model total MAE | close total MAE | model minus close mean |"
    )
    w("|---|---|---|---|---|---|---|")
    for name, v in _ordered(q["Q3_total_lean"], _Q3_ORDER):
        lt = v["vs_close_total"]
        w(
            f"| {_lab(name)} | {lt['n']} | {_pct(lt['model_over_lean_share'])} | {_pct(lt['realised_over_share_nonpush'])} | "
            f"{_f(lt['model_mae'])} | {_f(lt['close_mae'])} | {_f(lt['model_minus_close_mean'], 2, True)} |"
        )
    w("\nTotal bias (actual minus projected) by projected-total tier:\n")
    w("| config | tier | n | bias | MAE |")
    w("|---|---|---|---|---|")
    for name, blk in _ordered(q["Q3_total_lean"], _Q3_ORDER):
        for tier, v in sorted(blk["tiers"].items(), key=lambda kv: _tier_key(kv[0])):
            w(f"| {_lab(name)} | {tier} | {v['n']} | {_f(v.get('bias'), 2, True)} | {_f(v.get('mae'), 2)} |")
    w("\n### Q4 one-season-ahead FBS-FCS gap (fit <= s-1, score s): FBS-FCS bias / MAE (n)\n")
    w("| config | 2021 | 2022 | 2023 | 2024 |")
    w("|---|---|---|---|---|")
    for name, per in _ordered(
        q["Q4_one_season_ahead_fbs_fcs"],
        ["B0", "selected", "selected_fcs_block_off", "selected_fcs_block_k1", "selected_fcs_block_k2"],
    ):
        cells = []
        for s in ("2021", "2022", "2023", "2024"):
            c = per[s]["FBS-FCS"]
            cells.append(f"{_f(c['bias'], 2, True)} / {_f(c['mae'], 2)} ({c['n']})")
        w(f"| {_lab(name)} | " + " | ".join(cells) + " |")
    w("\n### Q5 home edge by season (non-neutral FBS-FBS)\n")
    w(
        "| season | n | empirical home margin | selected (SELECTION-BIASED): mean residual | selected: adaptive home term | M10 variant: mean residual | M10 mean adaptive term |"
    )
    w("|---|---|---|---|---|---|---|")
    m10 = q["Q5_home_edge_by_season_M10"]
    for s, v in sorted(q["Q5_home_edge_by_season_selected"].items()):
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
    for k, v in sorted(r["prior_verdicts"].items(), key=lambda kv: _prior_key(kv[0], _step_order(r))):
        w(f"| {k} | {v['inventory_item']} | {v['verdict']} |")
    w("")
    w("## Variants (labelled, never primary)\n")
    v2 = r["variants"]["V2_fit_without_2020"]["arm"]["metrics"]["all"]
    w(
        f"V2 (fit without 2020): margin MAE {_f(v2['margin_mae'])}, total MAE {_f(v2['total_mae'])}, log loss {_f(v2['log_loss'], 4)}."
    )
    w("V1 (CFBD priors): " + _sd(r["variants"]["V1_cfbd_priors"]) + "\n")
    return "\n".join(out) + "\n"
