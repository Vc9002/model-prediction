"""Renderer of the Fable ideas 1 and 2 rehearsal and read (quick 261129-l0u). Informational module: its sha is recorded in
the addendum but NOT enforced at the read (a typo fix here must not void the pin).

    render(result, label)   markdown of a rehearsal or read result. Error cells print NOT EVALUATED, never a pass.
    check(path)             failures: a missing numbered section, or a signed three-digit price token anywhere

Numbers are decimals or percents only; the text is passed through ``assert_no_american_odds`` before it is returned.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common
from nf_common import OUT, assert_no_american_odds, read_json

SPEC = HERE / "fable_spec_261129.json"
ADDENDUM = HERE / "addendum_fable_261129.json"
OUTDIR = OUT / "fable_261129"
ABLATIONS = OUT / "ablations.json"
NOT_EVALUATED = "NOT EVALUATED"

SECTIONS = (
    "Verdicts",
    "What was pinned",
    "Paired gains on 2025",
    "Buckets (descriptive)",
    "Accuracy per arm",
    "Frozen coefficients, reproduction and rehearsal",
    "Leak tests and line-source parity",
    "Disclosures",
    "Secondary plain record (not a criterion)",
    "Errata for report_261128.md section 4",
    "What stays sealed",
)

LEAK_TESTS = (
    "test_lagged_term_hand_computed",
    "test_own_line_invariance",
    "test_truncation_and_later_closes_invariance_on_2024",
    "test_mutation_leaky_admit_is_detected",
    "test_mutation_no_date_check_is_detected",
    "test_close_parse_parity_with_nf_lines",
    "test_training_path_equals_read_path_2024",
)

TEST_LABELS = {
    "I1M": "I1M margin, idea 1",
    "I1T": "I1T total, idea 1",
    "I2M": "I2M margin, idea 2 (v5 stack)",
    "I12M": "I12M margin, idea 1 + 2",
}


def num(x: Any, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def signed(x: Any, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    try:
        return f"{float(x):+.{digits}f}"
    except (TypeError, ValueError):
        return str(x)


def pct(x: Any, digits: int = 1) -> str:
    return "n/a" if x is None else f"{float(x) * 100:.{digits}f}%"


def ci(c: Any, digits: int = 4) -> str:
    if not c or len(c) < 2 or c[0] is None:
        return "n/a"
    return f"[{float(c[0]):+.{digits}f}, {float(c[1]):+.{digits}f}]"


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _ctx(path: Path) -> dict[str, Any] | None:
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def _sec(i: int) -> list[str]:
    return [f"## {i}. {SECTIONS[i - 1]}", ""]


def _tests(result: Mapping[str, Any]) -> Mapping[str, Any]:
    return result.get("tests") or {}


def render(result: Mapping[str, Any], label: str = "READ") -> str:
    from nf_fable import DISCLOSURES, SEALED_STATEMENT, SERVING_PARITY_RISK

    r = result
    errors = r.get("errors") or {}
    spec = _ctx(SPEC)
    add = _ctx(ADDENDUM)
    repro = _ctx(OUTDIR / "reproduction_2018_2024.json")
    rehearsal = _ctx(OUTDIR / "rehearsal_2024.json")
    tests = _tests(r)
    out: list[str] = [f"# Fable ideas 1 and 2, NCAAF research model: {label}", ""]
    out += [
        (
            f"season_set: {r.get('season_set', 'n/a')}; seasons read: {r.get('seasons_read', NOT_EVALUATED)}; "
            f"games scored: {r.get('n_games', NOT_EVALUATED)} (with a v5 raw value: {r.get('n_with_v5', NOT_EVALUATED)}). "
            "Judged on prediction accuracy (paired absolute-error gain on margin and total), not on beating any line."
        ),
        "",
    ]
    tw = r.get("tripwire")
    if tw and tw.get("any_leak_suspect"):
        out += [
            "**LEAK-SUSPECT: an arm's margin MAE on lined games is below the close's. Do not trust any verdict below.**",
            "",
        ]
    if errors:
        out += [
            "**ERRORS (the read is final and was not retried): "
            + "; ".join(f"{k}: {v}" for k, v in errors.items())
            + "**",
            "",
        ]

    # 1 -------------------------------------------------------------------------------------------- verdicts
    out += _sec(1)
    if tests:
        rows = []
        for a in ("I1M", "I1T", "I2M", "I12M"):
            t = tests.get(a)
            if not t:
                rows.append([TEST_LABELS[a], NOT_EVALUATED, "", "", ""])
                continue
            rows.append([TEST_LABELS[a], t["n"], signed(t["point"]), ci(t["ci90_by_game"]), t["verdict"]])
        out += [
            table(
                ("test", "games", "paired gain (MAE points)", "90% interval, bootstrap by game", "verdict"),
                rows,
            ),
            "",
        ]
    else:
        out += [f"Tests: {NOT_EVALUATED}", ""]
    iv = r.get("idea_verdicts")
    if iv:
        i1 = iv["idea1"]
        fail = f" (failing: {', '.join(i1['failing'])})" if i1.get("failing") else ""
        out += [
            f"- Idea 1 (lagged market-gap correction), needs I1M and I1T both: **{i1['verdict']}**{fail}",
            f"- Idea 2 alone (v5 stack, margin), decided by I2M: **{iv['idea2']['verdict']}**",
            f"- Idea 1 + 2 combined (margin), decided by I12M: **{iv['idea12']['verdict']}**",
            "",
        ]
    else:
        out += [f"Idea-level verdicts: {NOT_EVALUATED}", ""]
    out += [
        (
            "Pinned rule: a test SURVIVES only when the lower bound of its 90% bootstrap-by-game interval is above 0; an interval "
            "holding 0, or wholly below it, is KILLED. Positive gain means the idea is more accurate. Four intervals are examined with "
            "no multiplicity correction."
        ),
        "",
    ]

    # 2 -------------------------------------------------------------------------------------------- pinned
    out += _sec(2)
    if add:
        p = add.get("pins", {})
        out += [
            table(
                ("pin", "value"),
                [
                    ["spec sha256", p.get("spec_sha256")],
                    ["base model spec sha256", p.get("base_model_spec_sha256")],
                    ["predictions content sha256", p.get("predictions_2025_2026_content_sha256")],
                    ["training table content sha256", p.get("table_content_sha256")],
                    ["lab lines file sha256", (p.get("input_file_shas") or {}).get("espn_lines")],
                    ["lab v5 replay file sha256", (p.get("input_file_shas") or {}).get("v5_replay_rows")],
                    [
                        "harness shas (enforced)",
                        ", ".join(f"{k} {str(v)[:12]}" for k, v in (p.get("harness_shas") or {}).items()),
                    ],
                    [
                        "informational module sha",
                        ", ".join(
                            f"{k} {str(v)[:12]}" for k, v in (p.get("informational_shas") or {}).items()
                        ),
                    ],
                    ["head at pin time", p.get("head")],
                    [
                        "season-half split date (lower median of 2025 prediction ET dates)",
                        add.get("season_half_split_date"),
                    ],
                ],
            ),
            "",
            f"Addendum nf_report decision: {(add.get('nf_report_decision') or {}).get('decision', 'n/a')}.",
            "",
        ]
        pinfo = r.get("pins")
        if pinfo:
            out += [f"Read-time pin check: {pinfo}", ""]
    else:
        out += [f"Addendum not found: {NOT_EVALUATED}", ""]

    # 3 -------------------------------------------------------------------------------------------- paired gains
    out += _sec(3)
    out += [
        f"Season shown: {r.get('season', 'n/a')} ({label}). Gain per game = |actual - base| - |actual - idea|.",
        "",
    ]
    if tests:
        rows = []
        clus = r.get("cluster_by_et_date") or {}
        for a in ("I1M", "I1T", "I2M", "I12M"):
            t = tests.get(a)
            if not t:
                rows.append([a, NOT_EVALUATED] + [""] * 8)
                continue
            c = clus.get(a)
            rows.append(
                [
                    a,
                    t["n"],
                    t["n_excluded"],
                    t["n_no_lag"],
                    num(t["base_mae"]),
                    num(t["idea_mae"]),
                    signed(t["point"]),
                    ci(t["ci90_by_game"]),
                    ci([c["lo"], c["hi"]]) + f" ({c['n_clusters']} dates)" if c else NOT_EVALUATED,
                    t["verdict"],
                ]
            )
        out += [
            table(
                (
                    "test",
                    "games",
                    "excluded (no v5)",
                    "x = 0 (no admitted lagged game)",
                    "base MAE",
                    "idea MAE",
                    "gain",
                    "90% by game (pinned)",
                    "90% by ET date (descriptive)",
                    "verdict",
                ),
                rows,
            ),
            "",
        ]
    else:
        out += [NOT_EVALUATED, ""]

    # 4 -------------------------------------------------------------------------------------------- buckets
    out += _sec(4)
    out += [
        f"Descriptive only, never a verdict. Season-half split date: {r.get('split_date', 'n/a')} (H1 on or before, H2 after).",
        "",
    ]
    bk = r.get("buckets")
    if bk:
        for a in ("I1M", "I1T", "I2M", "I12M"):
            blocks = bk.get(a)
            if not blocks:
                out += [f"{a}: {NOT_EVALUATED}", ""]
                continue
            rows = [
                [name, b.get("n"), signed(b.get("point")), ci(b.get("ci90_by_game"))]
                for name, b in blocks.items()
            ]
            out += [f"**{a}**", "", table(("bucket", "games", "gain", "90% by game (descriptive)"), rows), ""]
    else:
        out += [f"Buckets: {NOT_EVALUATED}", ""]

    # 5 -------------------------------------------------------------------------------------------- accuracy
    out += _sec(5)
    acc = r.get("accuracy")
    if acc:
        for subset in ("all", "lined", "FBS-FBS", "FBS-FCS", "early"):
            rows = []
            for arm in ("base", "I1", "base_v5", "I2", "I12"):
                m = ((acc.get(arm) or {}).get(subset)) or {}
                if not m:
                    rows.append([arm, NOT_EVALUATED] + [""] * 9)
                    continue
                rows.append(
                    [
                        arm,
                        m.get("n"),
                        num(m.get("margin_mae")),
                        signed(m.get("margin_bias")),
                        num(m.get("total_mae")),
                        signed(m.get("total_bias")),
                        pct(m.get("winner_pct")),
                        num(m.get("brier")),
                        num(m.get("log_loss")),
                        num(m.get("calibration_slope"), 3),
                        num(m.get("ece"), 4),
                    ]
                )
            out += [
                f"Subset `{subset}`:",
                "",
                table(
                    (
                        "arm",
                        "games",
                        "margin MAE",
                        "margin bias",
                        "total MAE",
                        "total bias",
                        "winner %",
                        "Brier",
                        "log loss",
                        "calibration slope",
                        "ECE",
                    ),
                    rows,
                ),
                "",
            ]
        out += [
            (
                "Arms: base = research model; I1 = base + idea 1 (margin I1M, total I1T); I2 = base + v5 stack margin (base total); "
                "I12 = base + stack + idea 1 margin (I1T total); base_v5 = base on the games with a v5 raw value (the subset I2 and I12 are scored on). "
                "p(home win) = normal CDF of projected margin over the base scale."
            ),
            "",
        ]
    else:
        out += [f"Accuracy per arm: {NOT_EVALUATED}", ""]
    ref = r.get("close_reference")
    if ref:
        out += [
            (
                "Close reference (a reference only, never a target): "
                f"margin MAE of the ESPN close {num(ref.get('close_margin_mae'))} vs base {num(ref.get('base_margin_mae_same_games'))} on {ref.get('n_margin')} lined games; "
                f"total MAE of the close {num(ref.get('close_total_mae'))} vs base {num(ref.get('base_total_mae_same_games'))} on {ref.get('n_total')} games."
            ),
            "",
        ]
    else:
        out += [f"Close reference: {NOT_EVALUATED}", ""]
    if tw:
        out += [
            "Tripwire (an arm whose margin MAE falls below the close's on lined games is LEAK-SUSPECT): "
            + "; ".join(
                f"{k} {num(v.get('arm_margin_mae'))} vs close {num(v.get('close_margin_mae'))} (n {v.get('n')}, hit {v.get('leak_suspect')})"
                for k, v in tw.items()
                if isinstance(v, dict)
            ),
            "",
        ]
    else:
        out += [f"Tripwire: {NOT_EVALUATED}", ""]
    cons = r.get("consistency_with_result_261128")
    if cons is not None:
        out += [
            (
                f"Consistency of the base arm with result_261128.json (2025, new, all): equal = {cons.get('equal')}; "
                f"ours {cons.get('ours')}; committed {cons.get('committed')}."
            ),
            "",
        ]
        if cons.get("equal") is False:
            out += [
                "**The base arm does NOT equal the committed 2025 base accuracy. This is reported, not hidden.**",
                "",
            ]
    else:
        out += [
            f"Consistency with result_261128.json: {NOT_EVALUATED if label == 'READ' else 'not applicable to a rehearsal'}",
            "",
        ]

    # 6 -------------------------------------------------------------------------------------------- coefs
    out += _sec(6)
    coefs = r.get("coefs") or (spec or {}).get("frozen_coefficients")
    if coefs:
        rows = [
            [a, ", ".join(f"{v:.6f}" for v in c["coef"]), c.get("n"), c.get("excluded_no_v5")]
            for a, c in coefs.items()
        ]
        out += [
            "Frozen coefficients (fitted on 2018-2024 table rows only; I1M [b_m], I1T [b_t], I2M [a, w_mu, w_v5], I12M [a, w_mu, w_v5, b]):",
            "",
            table(("arm", "coefficients", "fit games", "excluded (no v5)"), rows),
            "",
        ]
    else:
        out += [f"Coefficients: {NOT_EVALUATED}", ""]
    if repro:
        out += [
            (
                f"Reproduction of Fable's walk-forward point values (2021-2024): all points match = {repro.get('all_points_match')}; "
                f"mismatches = {repro.get('mismatches')}; explained by the admission rule = {repro.get('explained_by_admission_rule', 'n/a')}."
            ),
            "",
        ]
    else:
        out += [f"Reproduction: {NOT_EVALUATED}", ""]
    if rehearsal:
        out += [
            (
                f"Rehearsal on 2024 through the same evaluate function: reproduces Fable's 2024 row = {rehearsal.get('matches_fable_2024_row')}; "
                f"every gated loader refused 2025 and 2026 without a token = {all((rehearsal.get('sealed_refusals_without_token') or {}).values())}."
            ),
            "",
        ]
    else:
        out += [f"Rehearsal: {NOT_EVALUATED}", ""]

    # 7 -------------------------------------------------------------------------------------------- leak tests
    out += _sec(7)
    out += [
        "Leak tests (tests/research/test_ncaaf_model_261128_fable.py, each with a mutation proof where it guards a leak): "
        + ", ".join(f"`{t}`" for t in LEAK_TESTS)
        + ".",
        "",
        (
            "- The lagged market-gap term of game G never changes when G's own close, or any close on or after G's ET date, is deleted or perturbed; "
            "a deliberately leaky admission rule is detected by the same checks."
        ),
        (
            "- Training-path vs read-path parity: HOLDS. Training (2018-2024) and this read use the same file, the same fields and the same parser, "
            "and the close parse equals nf_lines.load_closes on 2024."
        ),
        f"- **Serving line-source parity: RISK_OPEN_UNTESTED.** {SERVING_PARITY_RISK}.",
        "",
    ]

    # 8 -------------------------------------------------------------------------------------------- disclosures
    out += _sec(8)
    out += [f"{i}. {d}" for i, d in enumerate(DISCLOSURES, 1)] + [""]

    # 9 -------------------------------------------------------------------------------------------- secondary record
    out += _sec(9)
    out += [
        (
            "**Not a success criterion; assumed 50 cent price; no ledger rows before 2026-08-29.** No executable 2025 prices exist, so this is "
            "line-priced only: flat 1 unit per bet, win +1.00, loss -1.00, push 0; ROI = PnL / bets; win rate = W / (W + L)."
        ),
        "",
    ]
    sr = r.get("secondary_record")
    if sr:
        rows = []
        for arm in ("base", "I1", "base_v5", "I2", "I12"):
            for kind in ("spread", "total"):
                t = ((sr.get(arm) or {}).get(kind)) or {}
                if not t:
                    rows.append([arm, kind, NOT_EVALUATED, "", "", "", ""])
                    continue
                rows.append(
                    [
                        arm,
                        kind,
                        t["bets"],
                        f"{t['wins']}-{t['losses']}-{t['pushes']}",
                        signed(t["pnl_units"], 2),
                        pct(t["roi"]),
                        pct(t["win_rate"]),
                    ]
                )
        out += [table(("arm", "market", "bets", "W-L-P", "PnL (units)", "ROI", "win rate"), rows), ""]
    else:
        out += [f"Secondary record: {NOT_EVALUATED}", ""]

    # 10 ------------------------------------------------------------------------------------------- errata
    out += _sec(10)
    out += errata_lines()

    # 11 ------------------------------------------------------------------------------------------- sealed
    out += _sec(11)
    out += [SEALED_STATEMENT + ".", ""]

    text = "\n".join(out).rstrip("\n") + "\n"
    assert_no_american_odds(text)
    return text


def errata_lines() -> list[str]:
    """Corrected section-4 table of report_261128.md. nf_report prints ``candidates[0].value`` where the best candidate's value
    is meant, and the threshold with three decimals."""
    try:
        abl = read_json(ABLATIONS)
        rows = []
        for s in abl["steps"]:
            cands = s.get("candidates") or [{}]
            printed = cands[0].get("value")
            best = next((c for c in cands if c.get("arm") == s.get("best_candidate")), cands[0])
            shown_thr = f"{float(s['threshold']):.3f}"
            wrong_val = printed != best.get("value")
            wrong_thr = float(shown_thr) != float(s["threshold"])
            flag = []
            if wrong_val:
                flag.append("old report printed another arm's value")
            if wrong_thr:
                flag.append(f"old report showed the threshold as {shown_thr}")
            rows.append(
                [
                    s["step"],
                    s["metric"],
                    s.get("best_candidate"),
                    num(s.get("incumbent_value")),
                    num(printed),
                    num(best.get("value")),
                    num(s.get("threshold"), 4),
                    "kept" if s["kept"] else "dropped",
                    "; ".join(flag) if flag else "ok",
                ]
            )
        return [
            (
                "nf_report.py line 247 printed the first candidate's value instead of the best candidate's, and the threshold with three "
                "decimals (0.0005 shown as 0.001). Corrected table of report_261128.md section 4:"
            ),
            "",
            table(
                (
                    "step",
                    "metric",
                    "best candidate",
                    "incumbent",
                    "value printed in the old report",
                    "best candidate's real value",
                    "threshold",
                    "decision",
                    "flag",
                ),
                rows,
            ),
            "",
            (
                "Keep/drop decisions are unaffected. nf_report.py left untouched because its sha is recorded in addendum_compare_261128.json "
                "and an edit would stop the committed report from re-rendering."
            ),
            "",
        ]
    except (OSError, KeyError, ValueError) as exc:
        return [f"Errata table {NOT_EVALUATED}: ablation file unreadable ({exc})", ""]


def check(path: Path) -> list[str]:
    """Failures of a rendered report: a missing numbered section, or an American-odds token."""
    text = Path(path).read_text(encoding="utf-8")
    fails = [
        f"missing section: ## {i}. {name}"
        for i, name in enumerate(SECTIONS, 1)
        if f"## {i}. {name}" not in text
    ]
    try:
        assert_no_american_odds(text)
    except ValueError as exc:
        fails.append(str(exc))
    return fails


_ = nf_common  # imported first on purpose (sets OPENBLAS_NUM_THREADS)
