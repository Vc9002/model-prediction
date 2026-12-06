"""Markdown report and game-by-game CSV of the 2026 Fable vs production comparison (quick 261129-t1d). Rendering only.

``render(result, label)`` prints the 14 numbered sections. A missing or errored block prints NOT EVALUATED, never a pass.
Prices are probability cents, probabilities are percent, units carry a ``u``; no American odds anywhere.
"""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nf_common
import nf_fable26 as h

NOT_EVALUATED = "NOT EVALUATED"
SECTIONS: tuple[str, ...] = (
    "Verdict and tripwires",
    "What was pinned",
    "Production as logged vs Fable on identical picks",
    "Paired differences",
    "Disagreement games",
    "Accuracy against production's logged projections and on all 2026 games",
    "2026 confirmation of the 2025 verdicts",
    "Input coverage and fallbacks",
    "2025 reconstruction comparison (assumed 50 cent price)",
    "Descriptive breakdowns",
    "Leak tests, PIT and line-source parity",
    "Disclosures",
    "Consistency checks",
    "Game-by-game table",
)
MARKETS = ("moneyline", "spread", "total", "ALL")
COLUMN_LEGEND = (
    "prices are probability cents (ask_cents), probabilities are percent (prob_pct), units are suffixed _u; "
    "prod_* = production as logged, flat 1 u at the logged ask (prod_pnl_as_logged_u is the ledger's own pnl_units); "
    "base_* = the base model at 0%; fable_* = the Fable combined model; suffix t0, t3_5, t5 = the 0%, 3.5% and 5% decision "
    "rule; flag_* is AGREE, OPPOSITE_PRICED, OPPOSITE_NO_PRICE, FABLE_PASS or NO_PREDICTION; for OPPOSITE_NO_PRICE the "
    "fable_result is the complement result with no PnL (no executable opposite price)."
)


# ================================================================================================ formatting
def num(x: Any, nd: int = 4) -> str:
    return "n/a" if x is None else f"{float(x):.{nd}f}"


def pct(x: Any, nd: int = 1) -> str:
    return "n/a" if x is None else f"{100.0 * float(x):.{nd}f}%"


def units(x: Any, nd: int = 2) -> str:
    return "n/a" if x is None else f"{float(x):+.{nd}f}"


def ci(lo: Any, hi: Any, nd: int = 4) -> str:
    return "n/a" if lo is None or hi is None else f"[{float(lo):+.{nd}f}, {float(hi):+.{nd}f}]"


def table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rows]
    return [*out, ""]


def _bet_cells(s: Mapping[str, Any] | None) -> list[Any]:
    if not s or "bets" not in s:
        return ["n/a"] * 5
    return [
        s["bets"],
        f"{s['W']}-{s['L']}-{s['P']}",
        pct(s.get("win_rate")),
        pct(s.get("roi")),
        units(s.get("pnl")),
    ]


# ================================================================================================ sections
def s1(r: Mapping[str, Any]) -> list[str]:
    v = r["verdict"]
    out = [f"**Verdict by the pinned rule: {v['label']}**", ""]
    out += table(
        ["component", "interval (90%, by game)", "label"],
        [
            [
                "paired PnL per pick, pooled flat dedup cell at 0%",
                ci(*(v["paired_pnl_ci90"] or (None, None))),
                v["components"]["paired_pnl_thr0"],
            ],
            [
                "margin MAE gain vs production's logged projection (flat leg)",
                ci(*(v["margin_gain_ci90"] or (None, None))),
                v["components"]["margin_mae_gain"],
            ],
        ],
    )
    out.append(
        "BEATS PRODUCTION needs both lower bounds above 0; otherwise NOT SHOWN BETTER. All three thresholds and all three markets "
        "are reported below and none of them decides."
    )
    tw = r.get("tripwire_spread_win_rate") or {}
    out.append("")
    out.append(
        "Tripwires: "
        + "; ".join(
            f"spread win rate on {k}: {t['decided_bets']} decided bets, {pct(t['win_rate'])}, hit={t['hit']}"
            for k, t in tw.items()
        )
    )
    mae = r.get("tripwire_margin_mae_vs_close")
    if mae:
        out.append(
            f"Fable margin MAE vs the ESPN close on {mae['n']} lined 2026 games: {num(mae.get('fable_margin_mae'))} vs {num(mae.get('close_margin_mae'))}, hit={mae['leak_suspect']}"
        )
    return out


def s2(r: Mapping[str, Any]) -> list[str]:
    p = r["pins"]
    out = [
        f"- addendum sha256: `{p['addendum_sha256']}`",
        f"- fable spec sha256: `{p['spec_sha256']}`",
        f"- head at the read: `{p['head']}`",
    ]
    out.append(f"- season set `{r['season_set']}`; seasons read {r.get('seasons_read')}")
    out.append(
        "- model: margin = mu + I12M . [1, mu, v5 raw margin, x_m]; total = mu_t + I1T x_t; frozen coefficients, no refit."
    )
    c = r.get("coefs")
    if c:
        out.append(
            f"- I12M {[round(x, 6) for x in c['I12M']['coef']]}, I1T {[round(x, 6) for x in c['I1T']['coef']]}"
        )
    for i, t in enumerate(r.get("interpretations") or [], 1):
        out.append(f"- interpretation: {t}")
    return out


def s3(r: Mapping[str, Any]) -> list[str]:
    cf, cb = r["cells_fable"], r["cells_base"]
    out: list[str] = []
    for thr in h.THRESHOLDS:
        k = h.thr_key(thr)
        rows: list[list[Any]] = []
        for m in MARKETS:
            key = f"flat|ALL_dedup|{m}|ALL"
            if key not in cf:
                continue
            prod = cf[key]["production"]
            rows.append(
                [m, "production, flat 1u at logged ask", *_bet_cells(prod.get("flat_1u_at_logged_ask"))]
            )
            if thr == h.THRESHOLDS[0]:
                rows.append(
                    [m, "production, as logged (ledger units)", *_bet_cells(prod.get("as_logged_units"))]
                )
            rows.append([m, "base model", *_bet_cells((cb.get(key) or {}).get("new_model", {}).get(k))])
            rows.append([m, "**Fable**", *_bet_cells(cf[key].get("new_model", {}).get(k))])
        out.append(f"### Threshold {h.thr_label(thr)}")
        out.append("")
        out += table(["market", "arm", "bets", "W-L-P", "win rate", "ROI", "PnL (u)"], rows)
    out.append(
        "Production as logged is the same rows at every threshold (shown once). ROI = PnL / bets; win rate = W / (W + L)."
    )
    return out


def s4(r: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    rows: list[list[Any]] = []
    for m in MARKETS:
        for thr in h.THRESHOLDS:
            k = h.thr_key(thr)
            p = (r["cells_fable"].get(f"flat|ALL_dedup|{m}|ALL") or {}).get(
                "paired_new_minus_production", {}
            ).get(k) or {}
            c = p.get("ci90_by_game") or {}
            w = ((r.get("winrate_diff") or {}).get(m) or {}).get(k) or {}
            fb = ((r.get("fable_minus_base") or {}).get(k) if m == "ALL" else None) or {}
            fc = fb.get("ci90_by_game") or {}
            rows.append([
                m, h.thr_label(thr), p.get("pairs"), units(p.get("mean_diff_pnl_per_pick"), 4), ci(c.get("lo"), c.get("hi")),
                c.get("n_clusters"), units(w.get("point"), 4) if w.get("point") is not None else "n/a", ci(w.get("lo"), w.get("hi")),
                (units(fb.get("mean_diff_pnl_per_pick"), 4) + " " + ci(fc.get("lo"), fc.get("hi"))) if fb else "",
            ])  # fmt: skip
    out += table(
        [
            "market",
            "thr",
            "pairs",
            "Fable minus production, PnL per pick (u)",
            "90% by game",
            "games",
            "win-rate difference",
            "90% by game",
            "descriptive: Fable minus base, PnL per pick",
        ],
        rows,
    )
    out.append(
        "Rows are the picks both can be scored on (a prediction exists and the opposite price exists where Fable prefers the other side). 2000 resamples of whole games, a fresh default_rng(0)."
    )
    out.append(
        "On the rows with no executable opposite price an opposite preference is excluded, so the paired difference there equals minus production's PnL on Fable's passes; see the provenance cells in section 10."
    )
    return out


def s5(r: Mapping[str, Any]) -> list[str]:
    d = r["disagreement"]
    out: list[str] = []
    for thr in h.THRESHOLDS:
        k = h.thr_key(thr)
        rows = []
        for scope in ("ALL", *h.nf_cmpread.MARKETS):
            for flag in h.FLAGS:
                s = d[k][f"{scope}|{flag}"]
                p, f = s["production"], s.get("fable") or {}
                fw = f"{f['W']}-{f['L']}-{f['P']}" if "W" in f else (f.get("note") or "")
                rows.append([scope, flag, s["rows"], f"{p['W']}-{p['L']}-{p['P']}", pct(p["win_rate"]), units(p["pnl_u"]), pct(p["roi"]), fw,
                             units(f.get("pnl_u")) if f.get("pnl_u") is not None else ""])  # fmt: skip
        out.append(f"### Disagreement subsets at {h.thr_label(thr)} (production = flat 1u at the logged ask)")
        out.append("")
        out += table(
            [
                "scope",
                "flag",
                "rows",
                "production W-L-P",
                "win rate",
                "PnL (u)",
                "ROI",
                "Fable W-L-P",
                "Fable PnL (u)",
            ],
            rows,
        )
    gbg = r["game_by_game"]
    dis = [g for g in gbg if g["flag_t0"] != "AGREE"]
    out.append(f"### Every disagreement row at 0% ({len(dis)} rows, by date)")
    out.append("")
    rows = [
        [g["et_date"], f"{g['away']} at {g['home']}", g["market"], g["line"], g["prod_selection"], num(g["prod_prob_pct"], 1), num(g["prod_ask_cents"], 1),
         g["prod_result"], units(g["prod_pnl_flat_u"]), g["fable_side_t0"], g["fable_selection_t0"], num(g["fable_prob_pct"], 1), g["fable_result_t0"], units(g["fable_pnl_u_t0"]) if g["fable_pnl_u_t0"] is not None else "",
         g["flag_t0"]]
        for g in sorted(dis, key=lambda x: (x["et_date"], x["event_id"], x["market"]))
    ]  # fmt: skip
    out += table(
        [
            "date",
            "game",
            "market",
            "line",
            "prod pick",
            "prod prob %",
            "prod ask c",
            "prod result",
            "prod PnL u",
            "Fable side",
            "Fable pick",
            "Fable prob %",
            "Fable result",
            "Fable PnL u",
            "flag",
        ],
        rows,
    )
    return out


def s6(r: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    a = r["accuracy_as_logged"]
    for name, title in (
        ("flat", "Flat tier (the pinned leg)"),
        ("flat_plus_main_descriptive", "Flat plus main (descriptive only)"),
    ):
        b = a[name]
        out.append(
            f"### {title}: {b['n']} games of {b['n_games_requested']}; excluded {b['excluded']}; by status {b.get('by_status')}"
        )
        out.append("")
        if "margin" in b:
            out += table(
                ["head", "production MAE", "Fable MAE", "gain (production minus Fable)", "90% by game"],
                [
                    [
                        k,
                        num(b[k]["production_mae"]),
                        num(b[k]["fable_mae"]),
                        units(b[k]["gain_point"], 4),
                        ci(*b[k]["gain_ci90_by_game"]),
                    ]
                    for k in ("margin", "total")
                ],
            )
    g = r["all_games"]
    acc = g["accuracy"]
    rows = [
        [
            arm,
            m["all"].get("n"),
            num(m["all"].get("margin_mae")),
            num(m["all"].get("total_mae")),
            pct(m["all"].get("winner_pct")),
            num(m["all"].get("brier")),
            num(m["all"].get("log_loss")),
        ]
        for arm, m in acc.items()
    ]
    out.append(
        f"### All {g['n_games']} final 2026 games (Fable = base on the {g['n_gap_excluded']} lag-gap games)"
    )
    out.append("")
    out += table(["arm", "n", "margin MAE", "total MAE", "winner %", "Brier", "log loss"], rows)
    c = g.get("close_reference")
    if c:
        out.append(
            f"ESPN close, reference only: margin MAE {num(c['close_margin_mae'])} on {c['n_margin']} lined games (base {num(c['base_margin_mae_same_games'])}, Fable {num(c['fable_margin_mae_same_games'])}); total MAE {num(c['close_total_mae'])} on {c['n_total']} (base {num(c['base_total_mae_same_games'])}, Fable {num(c['fable_total_mae_same_games'])})."
        )
    return out


def s7(r: Mapping[str, Any]) -> list[str]:
    g = r["all_games"]
    out = [
        f"Gap games excluded and counted: {g['n_gap_excluded']} of {g['n_games']}; games with v5: {g['n_with_v5']}.",
        "",
    ]
    rows = []
    for arm in ("I12M", "I1T", "I1M", "I2M"):
        t = g["tests"].get(arm)
        c = (r.get("confirmation") or {}).get(arm)
        if not t:
            rows.append([arm, NOT_EVALUATED, "", "", "", ""])
            continue
        lab = c["label"] if c else "descriptive"
        rows.append(
            [
                arm,
                t["n"],
                num(t["base_mae"]),
                num(t["idea_mae"]),
                f"{t['point']:+.4f} {ci(*t['ci90_by_game'])}",
                lab,
            ]
        )
    out += table(["arm", "n games", "base MAE", "idea MAE", "paired MAE gain, 90% by game", "label"], rows)
    out.append(
        "I12M and I1T are CONFIRMED only when the lower bound is above 0. I1M and I2M are descriptive."
    )
    return out


def s8(r: Mapping[str, Any]) -> list[str]:
    out = [
        f"Cohort: {r['cohort']['dedup_rows']} dedup rows of {r['cohort']['pinned_flat_rows']} pinned flat rows; join audit {r['join_audit']}.",
        "",
    ]
    fc, codes = r["fallback_counts"], r["fallback_codes"]
    out += table(
        ["status", "rows", "meaning"],
        [
            ["FULL", fc["FULL"], "lag closes complete, v5 raw present: I12M margin and I1T total"],
            ["NO_V5_MARGIN_BASE", fc["NO_V5_MARGIN_BASE"], f"{h.NO_CALL_V5}: base margin, I1T total"],
            ["LAG_GAP_BASE", fc["LAG_GAP_BASE"], f"{h.NO_CALL_LAG}: base margin and total"],
            ["NO_BASE_PREDICTION", fc["NO_BASE_PREDICTION"], "no prediction: excluded from every pick cell"],
        ],
    )
    out.append(f"Reason codes: {codes}")
    if r.get("pre_claim"):
        out.append(f"Pre-claim ledger dry-select (status only): {r['pre_claim']}")
    lc = r.get("load_counts") or {}
    out.append(f"2026 loads: {lc}")
    g = r.get("all_games") or {}
    if g:
        out.append(
            f"All-games leg: {g.get('n_games')} final games, {g.get('n_gap_excluded')} lag gaps, {g.get('n_with_v5')} with v5, {g.get('n_lined_margin')} with a spread close."
        )
    return out


def s9(r: Mapping[str, Any]) -> list[str]:
    d = r["descriptive_2025"]
    out = [
        f"**{d['label']}**",
        "",
        f"v5.2 reconstruction rows {d['n_v52_rows']}; common games {d['common_games']} ({d['common_games_with_spread_close']} with a spread close).",
    ]
    rows = []
    for arm, m in d["restricted_secondary_record"].items():
        for mk in ("spread", "total"):
            t = m[mk]
            rows.append(
                [
                    arm,
                    mk,
                    t["bets"],
                    f"{t['wins']}-{t['losses']}-{t['pushes']}",
                    pct(t["win_rate"]),
                    pct(t["roi"]),
                    units(t["pnl_units"]),
                ]
            )
    out += table(["arm", "market", "bets", "W-L-P", "win rate", "ROI", "PnL (u)"], rows)
    for k in ("paired_record_I12_minus_v52", "paired_record_I12_minus_base"):
        for mk, v in (d.get(k) or {}).items():
            out.append(
                f"- {k} {mk}: {v['mean_diff_units_per_game']:+.4f} u per game over {v['n']} games, 90% by game {ci(*v['ci90_by_game'])}"
            )
    e = d.get("equals_committed_l0u")
    if e:
        out.append(
            f"- Fable I12 plain record equals the committed l0u result: {e['equal']} (spread {e['spread']}, total {e['total']})"
        )
    return out


def s10(r: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    rows = []
    for key, c in sorted(r["cells_fable"].items()):
        label = key.replace("|", " / ")
        if "error" in c:
            rows.append([label, f"ERROR {c['error']}", "", "", "", ""])
            continue
        p = c["production"].get("flat_1u_at_logged_ask") or {}
        f = c["new_model"].get("0.000") or {}
        rows.append(
            [
                label,
                p.get("bets"),
                units(p.get("pnl")),
                f.get("bets"),
                units(f.get("pnl")),
                pct(f.get("win_rate")),
            ]
        )
    out += ["### Market and provenance cells at 0% (production flat 1u vs Fable)", ""]
    out += table(
        ["cell", "production bets", "production PnL u", "Fable bets", "Fable PnL u", "Fable win rate"], rows
    )
    i1 = r.get("cells_i1_sensitivity", {}).get(h.HEADLINE_CELL)
    if i1:
        rows = [[h.thr_label(t), *_bet_cells(i1["new_model"].get(h.thr_key(t)))] for t in h.THRESHOLDS]
        out += ["### I1 PIT-clean sensitivity (no v5 input; I1M was KILLED in 2025), pooled", ""]
        out += table(["thr", "bets", "W-L-P", "win rate", "ROI", "PnL (u)"], rows)
    pe = r["cells_fable"][h.HEADLINE_CELL]["production_by_logged_edge"]
    rows = [
        [h.thr_label(float(k)), *_bet_cells((v or {}).get("flat_1u_at_logged_ask"))]
        for k, v in sorted(pe.items())
    ]
    out += ["### Production restricted to logged edge at or above the threshold (flat 1u)", ""]
    out += table(["logged edge >=", "bets", "W-L-P", "win rate", "ROI", "PnL (u)"], rows)
    d = r.get("descriptive_2026_accuracy")
    if d:
        out.append(str(d))
    return out


def s11(r: Mapping[str, Any]) -> list[str]:
    out = [
        "- Point-in-time: a game's lagged term uses only ESPN closes of earlier final games of the same team admitted at the row's own decision time (strictly earlier ET date, kickoff + 5 h <= T_row), through forward_core.forward_closes (fetched at or after kickoff + 5 h). Tests with mutation proofs show a game's own close and every later close never move its term.",
        "- The v5 replay admits games that kicked off strictly before the target, which is later than T_row, and was run on 2026-11-21 with the then-current code. It differs from what production logged live (aggregate below). It is kept because the coefficients were fitted on it.",
        "- Line source: the coefficients were fitted on ESPN consensus closes; the 2026 closes are the same file family, fetched on 2026-11-15 after the fact; ledger prices are Polymarket or ESPN consensus quotes. Serving parity: RISK_OPEN_UNTESTED.",
    ]
    pf = r.get("pinned_facts")
    if pf is None:
        out.append(
            f"- pinned outcome-free facts (replay vs live v5, parity checks): {NOT_EVALUATED} (no pinned facts in this result)"
        )
        pf = {}
    if pf.get("replay_vs_live_v5"):
        out.append(f"- replay vs live v5 (pinned aggregate): {pf['replay_vs_live_v5']}")
    if pf.get("probability_parity"):
        out.append(
            f"- probability parity at pin: {pf['probability_parity']}; close parity <= 2024: {pf.get('close_parity_le_2024')}; v5 parity <= 2024: {pf.get('v5_parity_le_2024')}"
        )
    return out


def s12(r: Mapping[str, Any]) -> list[str]:
    return [f"{i}. {t}" for i, t in enumerate(r["disclosures"], 1)]


def s13(r: Mapping[str, Any]) -> list[str]:
    rows = [[k, v["equal"], v["ours"], v["committed"]] for k, v in r["consistency"].items()]
    out = table(["check", "equal", "ours", "committed"], rows)
    bad = [k for k, v in r["consistency"].items() if not v["equal"]]
    out.append("Mismatches: " + (", ".join(bad) if bad else "none"))
    return out


def s14(r: Mapping[str, Any]) -> list[str]:
    c = r["csv"]
    return [
        f"CSV: `{c['path']}` with {c['rows']} rows (one per cohort game-market dedup row).",
        "",
        "Columns: " + ", ".join(h.GBG_COLUMNS),
        "",
        COLUMN_LEGEND,
    ]


_SECTION_FNS: tuple[Callable[[Mapping[str, Any]], list[str]], ...] = (
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    s8,
    s9,
    s10,
    s11,
    s12,
    s13,
    s14,
)


def render(result: Mapping[str, Any], label: str = "READ") -> str:
    lines = [f"# Fable combined model vs production as logged, 2026 game by game: {label}", ""]
    errors = result.get("errors") or {}
    if errors:
        lines += ["**ERRORS (blocks that failed are NOT EVALUATED below):**", ""]
        lines += [f"- {k}: {v}" for k, v in errors.items()]
        lines.append("")
    leak = []
    for k, t in (result.get("tripwire_spread_win_rate") or {}).items():
        if t.get("hit"):
            leak.append(f"spread win rate {pct(t['win_rate'])} on {t['decided_bets']} decided bets ({k})")
    tw = result.get("tripwire_margin_mae_vs_close") or {}
    if tw.get("leak_suspect"):
        leak.append(
            f"Fable margin MAE {num(tw['fable_margin_mae'])} below the ESPN close's {num(tw['close_margin_mae'])} on {tw['n']} lined games"
        )
    if leak:
        lines += ["**LEAK-SUSPECT: " + "; ".join(leak) + "**", ""]
    for n, (title, fn) in enumerate(zip(SECTIONS, _SECTION_FNS, strict=True), 1):
        lines += [f"## {n}. {title}", ""]
        try:
            body = fn(result)
        except Exception as exc:  # noqa: BLE001 - a missing block is NOT EVALUATED, never a pass
            body = [f"{NOT_EVALUATED} ({type(exc).__name__}: {exc})"]
        lines += [*body, ""]
    text = "\n".join(lines).rstrip() + "\n"
    nf_common.assert_no_american_odds(text)
    return text


# ================================================================================================ CSV and checks
def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """LF, a fixed column order, prices in cents, probabilities in percent, units suffixed _u. None is an empty cell."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(h.GBG_COLUMNS), lineterminator="\n", extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r[k]) for k in h.GBG_COLUMNS})


def check(path: Path, *, csv_path: Path | None = None, expected_rows: int | None = None) -> list[str]:
    """Failures: a missing section, American-odds text (report or CSV), or a CSV row count different from the cohort count."""
    fails: list[str] = []
    text = Path(path).read_text(encoding="utf-8")
    for n, title in enumerate(SECTIONS, 1):
        if f"## {n}. {title}" not in text:
            fails.append(f"missing section {n}: {title}")
    try:
        nf_common.assert_no_american_odds(text)
    except Exception as exc:  # noqa: BLE001
        fails.append(f"report: {exc}")
    cp = csv_path or Path(path).parent / "game_by_game_2026.csv"
    if expected_rows is None:
        rj = Path(path).parent / "result_fable26_261129.json"
        if rj.exists():
            expected_rows = (json.loads(rj.read_text(encoding="utf-8")).get("cohort") or {}).get("dedup_rows")
    if cp.exists():
        body = cp.read_text(encoding="utf-8")
        try:
            nf_common.assert_no_american_odds(body)
        except Exception as exc:  # noqa: BLE001
            fails.append(f"csv: {exc}")
        n_rows = sum(1 for _ in csv.DictReader(body.splitlines()))
        if expected_rows is not None and n_rows != expected_rows:
            fails.append(f"csv has {n_rows} rows, the cohort has {expected_rows}")
    elif expected_rows is not None:
        fails.append(f"csv missing: {cp}")
    return fails
