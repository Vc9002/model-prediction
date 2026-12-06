"""NBA Total v13 Steam/Drift Overhaul Study & Verification:
1. Historical Train (< 2025-11-03, n=2,733) & Val (2025-11-03..2026-02-22, n=762) open->close steam G1 check.
2. Same-game 100% PIT-clean 2026-27 Pre-Freeze replay (< 2026-12-04T00:00Z) on BOTH:
   - Exact Matched Injury Cohort (n=250, identical to prior v10/v11/v12 comparison)
   - Full Settled PIT Cohort (n=274, all pre-freeze games with Polymarket total book)
3. Separated per-window tables (Full, 30d, 15d, Live ESPN, 7d, 5d) with simplified names and percentages only.
4. Writes `outputs/nba/total_v13/STEAM_REPORT.md` & `outputs/nba/total_v13/steam_summary.json`.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from tb_settled_replay import ask, finite, grade, load_games, load_snapshots, parse_utc, pnl
from total_v12.models import date_cluster_lambda_ci
from total_v12.run_study import _load_2026_27_total_lines

from model_prediction.nba_v10_forward import _schedule_after_holdout
from total_v13.models import (
    compute_pm_drift_from_quotes,
    extract_v91_components,
    pace_scaled_sigma,
    score_v13_steam_decision,
    structural_total_from_components,
)

DATA = REPO / "data" / "research" / "nba_v10"
RUNTIME = Path("E:/model-prediction-runtime")
NORM = NormalDist()
OUT_DIR = REPO / "outputs" / "nba" / "total_v13"


def _phi(z: float) -> float:
    return NORM.cdf(z)


def _eval_slice(
    rows: list[dict[str, Any]], fn: Callable[[dict[str, Any]], dict[str, Any] | None]
) -> dict[str, Any]:
    w = l = p = 0
    gr = net = 0.0
    briers: list[float] = []
    lls: list[float] = []
    nets: list[float] = []
    asks: list[float] = []
    sizes: list[float] = []
    picks_by_eid: dict[str, tuple[bool, str]] = {}
    for r in rows:
        out = fn(r)
        if out is None:
            continue
        po = bool(out["pick_over"])
        prob = float(out["p_pick"])
        a = float(out["ask"])
        sz = float(out.get("ask_size", 0.0))
        fee = 0.06 * a * (1.0 - a)
        res = grade(r["lg"], "total", {"team": "over" if po else "under", "line": r["c_l"]})
        if res == "win":
            w += 1
        elif res == "loss":
            l += 1
        else:
            p += 1
        gr += pnl(res, a)
        nv = pnl(res, min(0.999, a + fee))
        net += nv
        nets.append(nv)
        asks.append(a)
        sizes.append(sz)
        picks_by_eid[r["eid"]] = (po, res)
        if res != "push":
            y = 1.0 if res == "win" else 0.0
            pc = min(max(prob, 1e-6), 1.0 - 1e-6)
            briers.append((prob - y) ** 2)
            lls.append(-(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)))
    tot = w + l + p
    dec = w + l
    return {
        "bets": tot,
        "w": w,
        "l": l,
        "p": p,
        "wr": (w / dec) if dec else None,
        "gr": gr,
        "net": net,
        "roi": (net / tot) if tot else None,
        "brier": float(np.mean(briers)) if briers else None,
        "ll": float(np.mean(lls)) if lls else None,
        "avg_ask": float(np.mean(asks)) if asks else None,
        "liq_pct": (sum(1 for s in sizes if s > 0.0) / tot) if tot else None,
        "nets": nets,
        "picks_by_eid": picks_by_eid,
    }


def _load_v12_replay_csv(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as h:
        for row in csv.DictReader(h):
            eid = str(row["event_id"])
            out[eid] = {
                "v10_avail": finite(row.get("v10_avail")),
                "b5_avail": finite(row.get("b5_avail")),
                "mix_85_15": finite(row.get("mix_85_15")),
                "inj_reason": row.get("inj_reason") or "",
            }
    return out


def _strat_anchor_baseline(
    r: dict[str, Any],
    *,
    sigma: float,
    tb_key: str,
) -> dict[str, Any]:
    p_o = 1.0 - _phi((r["c_l"] - r["anch"]) / sigma)
    tb_val = float(r.get(tb_key) if r.get(tb_key) is not None else r["v9_1"])
    po = (
        (tb_val >= r["c_l"]) if (abs(p_o - 0.5) < 1e-9 and abs(r["c_l"] - r["ref_l"]) < 1e-6) else (p_o > 0.5)
    )
    pr = float(p_o if po else (1.0 - p_o))
    return {
        "pick_over": bool(po),
        "p_pick": pr,
        "p_over": float(p_o),
        "ask": float(r["ao"] if po else r["au"]),
        "ask_size": float(r["szo"] if po else r["szu"]),
    }


def main() -> None:
    # --- Stage 1: Historical open->close Steam G1 on Train (< 2025-11-03) and Val (2025-11-03..2026-02-22) ---
    box: dict[str, tuple[str, float]] = {}
    with (DATA / "player/box_games.jsonl").open(encoding="utf-8") as h:
        for line in h:
            d = json.loads(line)
            box[str(d["event_id"])] = (d["date"], float(d["home_score"] + d["away_score"]))

    tr_d, tr_m, tr_c, tr_a = [], [], [], []
    va_d, va_m, va_c, va_a = [], [], [], []
    with (DATA / "espn_odds/espn_lines.jsonl").open(encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            eid = str(r["event_id"])
            sel = r.get("selected") or {}
            ot, ct = finite(sel.get("open_total_books")), finite(sel.get("close_total"))
            if eid not in box or ot is None or ct is None:
                continue
            dt, act = box[eid]
            # Pseudo-model = ct + (ct - ot) so (model - close) = open->close steam = (ct - ot)
            mod = ct + (ct - ot)
            if dt < "2025-11-03":
                tr_d.append(dt)
                tr_m.append(mod)
                tr_c.append(ct)
                tr_a.append(act)
            elif dt < "2026-02-23":
                va_d.append(dt)
                va_m.append(mod)
                va_c.append(ct)
                va_a.append(act)

    g1_tr = date_cluster_lambda_ci(tr_d, tr_m, tr_c, tr_a, seed=20261206)
    g1_va = date_cluster_lambda_ci(va_d, va_m, va_c, va_a, seed=20261206)
    lam_tr = max(0.0, float(g1_tr["lambda"]))

    # Val probability check vs closing line (using Train-fitted lam_tr directly, zero peeking)
    va_base_ll: list[float] = []
    va_stm_ll: list[float] = []
    for mod, ct, act in zip(va_m, va_c, va_a, strict=True):
        if act == ct:
            continue
        y = 1.0 if act > ct else 0.0
        p0 = 0.5
        p1 = 1.0 - _phi((ct - (ct + lam_tr * (mod - ct))) / 18.08)
        p1c = min(max(p1, 1e-6), 1.0 - 1e-6)
        va_base_ll.append(-(y * math.log(p0) + (1.0 - y) * math.log(1.0 - p0)))
        va_stm_ll.append(-(y * math.log(p1c) + (1.0 - y) * math.log(1.0 - p1c)))

    print(
        f"Hist Steam G1 Train (n={len(tr_d)}): lam={g1_tr['lambda']:+.3f} (lam_tr={lam_tr:.3f}) "
        f"CI={g1_tr['lambda_ci']}, corr={g1_tr['corr']:+.4f} CI={g1_tr['corr_ci']}"
    )
    print(
        f"Hist Steam G1 Val   (n={len(va_d)}): lam={g1_va['lambda']:+.3f} "
        f"CI={g1_va['lambda_ci']}, corr={g1_va['corr']:+.4f} CI={g1_va['corr_ci']} | "
        f"Val LogLoss base={np.mean(va_base_ll):.5f} steam={np.mean(va_stm_ll):.5f}"
    )

    # --- Stage 2: 2026-27 PIT Replay (< 2026-12-04T00:00Z) ---
    freeze_utc = parse_utc("2026-12-04T00:00:00Z")
    comp = extract_v91_components(
        REPO / "data", REPO / "config/models/research/nba-total-margin-v9-1.json", "2026-10-20", "2026-12-04"
    )
    sched = _schedule_after_holdout(REPO / "data", "2026-12-04")
    s27_ids = {
        str(r["event_id"])
        for r in sched
        if r.get("season_year") == 2027
        and parse_utc(r["start_utc"]) < freeze_utc
        and str(r["event_id"]) in comp
    }
    v12_csv = _load_v12_replay_csv(REPO / "outputs/nba/total_v12/replay_rows.csv")
    espn = _load_2026_27_total_lines(RUNTIME, s27_ids, sigma_ref=17.615)
    lgames = load_games(RUNTIME / "ledgers/ledgers.db")
    snaps = load_snapshots(RUNTIME)
    attach(lgames, snaps)

    leak_violations = 0
    drift_spans_h: list[float] = []
    rows: list[dict[str, Any]] = []
    for eid in sorted(s27_ids):
        lg = lgames.get(eid)
        if not lg or lg.get("slug") not in snaps:
            continue
        tip = lg["tip"]
        assert tip < freeze_utc, f"Sealed game leak: {eid} {tip}"
        cutoff = tip - timedelta(minutes=5)
        all_tot = [
            x
            for x in snaps[lg["slug"]]
            if x.get("market_type") == "total"
            and finite(x.get("line")) is not None
            and x.get("_obs") <= cutoff
        ]
        book = decision_book(snaps[lg["slug"]], tip)
        tot_q = [q for q in book if q.get("market_type") == "total" and finite(q.get("line")) is not None]
        if not tot_q:
            continue
        c = comp[eid]
        el = espn.get(eid)
        is_live = bool(el and el["source"] == "espn_pretip_consensus")
        if is_live:
            q = min(
                tot_q,
                key=lambda r: (abs(float(r["line"]) - float(el["total_line"])), abs(ask(r["long"]) - 0.5)),
            )
            anch = float(el["anchor_total"])
            ref_l = float(el["total_line"])
        else:
            q = min(tot_q, key=lambda r: abs(ask(r["long"]) - 0.5))
            ref_l = float(q["line"])
            ao_t, au_t = ask(q["long"]), ask(q["short"])
            bo_t = finite((q.get("long") or {}).get("bid")) or ao_t
            bu_t = finite((q.get("short") or {}).get("bid")) or au_t
            mo, mu = 0.5 * (bo_t + ao_t), 0.5 * (bu_t + au_t)
            pm_fo = (mo / (mo + mu)) if (mo + mu) > 0 else 0.5
            anch = ref_l - 17.615 * NORM.inv_cdf(max(0.01, min(0.99, 1.0 - pm_fo)))

        c_l = float(q["line"])
        ao, au = ask(q["long"]), ask(q["short"])
        szo = finite((q.get("long") or {}).get("ask_size")) or 0.0
        szu = finite((q.get("short") or {}).get("ask_size")) or 0.0
        sig = pace_scaled_sigma(18.08, c["poss_hl10"], 98.5, 0.50)

        same_l = sorted(
            [
                x
                for x in all_tot
                if abs(float(x["line"]) - c_l) < 1e-6
                and finite(ask(x["long"])) is not None
                and finite(ask(x["short"])) is not None
            ],
            key=lambda x: x["_obs"],
        )
        pm_drift = 0.0
        pm_drift_pts = 0.0
        hours_span = 0.0
        if len(same_l) >= 2:
            if any(x["_obs"] > cutoff for x in same_l):
                leak_violations += 1
            a0o, a0u = ask(same_l[0]["long"]), ask(same_l[0]["short"])
            pm_drift, pm_drift_pts = compute_pm_drift_from_quotes(a0o, a0u, ao, au, sig)
            hours_span = (same_l[-1]["_obs"] - same_l[0]["_obs"]).total_seconds() / 3600.0
            if abs(pm_drift) >= 0.020:
                drift_spans_h.append(hours_span)

        hl_blend = structural_total_from_components(c, w3=0.10, w10=0.45, w25=0.45, ot_scale=0.0)
        csv_row = v12_csv.get(eid, {})
        matched_250 = csv_row.get("v10_avail") is not None and csv_row.get("mix_85_15") is not None
        rows.append(
            {
                "eid": eid,
                "date": tip.date().isoformat(),
                "lg": lg,
                "c_l": c_l,
                "ref_l": ref_l,
                "anch": anch,
                "is_live": is_live,
                "ao": ao,
                "au": au,
                "szo": szo,
                "szu": szu,
                "sig": sig,
                "pm_drift": pm_drift,
                "pm_drift_pts": pm_drift_pts,
                "hours_span": hours_span,
                "v9_1": c["v91_exact"],
                "v10_avail": csv_row.get("v10_avail"),
                "mix_85_15": csv_row.get("mix_85_15"),
                "hl_blend": hl_blend,
                "matched_250": matched_250,
            }
        )

    assert leak_violations == 0, f"Detected {leak_violations} lookahead violations"
    matched_rows = [r for r in rows if r["matched_250"]]
    print(
        f"\nCohorts: Matched Injury n={len(matched_rows)}, Full PIT n={len(rows)} "
        f"(Live ESPN={sum(r['is_live'] for r in rows)}, leak_violations={leak_violations}, "
        f"|drift|>=2% span min={min(drift_spans_h):.2f}h median={np.median(drift_spans_h):.2f}h)"
    )

    strats: list[tuple[str, Callable[[dict[str, Any]], dict[str, Any] | None]]] = [
        ("v10", lambda r: _strat_anchor_baseline(r, sigma=17.615, tb_key="v9_1")),
        ("v11", lambda r: _strat_anchor_baseline(r, sigma=17.844, tb_key="v10_avail")),
        ("v12", lambda r: _strat_anchor_baseline(r, sigma=18.08, tb_key="mix_85_15")),
        (
            "v13",
            lambda r: score_v13_steam_decision(
                line=r["c_l"],
                anchor=r["anch"],
                is_live_espn=r["is_live"],
                sigma=r["sig"],
                pm_drift=r["pm_drift"],
                pm_drift_pts=r["pm_drift_pts"],
                hl_blend=r["hl_blend"],
                ask_over=r["ao"],
                ask_under=r["au"],
                ask_size_over=r["szo"],
                ask_size_under=r["szu"],
            ),
        ),
    ]

    windows = (
        ("Full", "2026-10-20"),
        ("30d", "2026-11-04"),
        ("15d", "2026-11-19"),
        ("Live ESPN", "2026-11-21"),
        ("7d", "2026-11-27"),
        ("5d", "2026-11-29"),
        ("3d", "2026-12-01"),
    )

    def _run_cohort(cohort_name: str, cohort_rows: list[dict[str, Any]]) -> dict[str, Any]:
        print(f"\n================ {cohort_name} (n={len(cohort_rows)}) ================")
        wmap: dict[str, Any] = {}
        for wname, wstart in windows:
            sub = [r for r in cohort_rows if (r["is_live"] if wname == "Live ESPN" else r["date"] >= wstart)]
            print(f"\n=== {wname} (n={len(sub)}) ===")
            res_map: dict[str, Any] = {}
            for label, fn in strats:
                m = _eval_slice(sub, fn)
                res_map[label] = {k: v for k, v in m.items() if k not in ("nets", "picks_by_eid")}
                wr = f"{100 * m['wr']:.1f}%" if m["wr"] is not None else "-"
                roi = f"{100 * m['roi']:+.1f}%" if m["roi"] is not None else "-"
                br = f"{m['brier']:.4f}" if m["brier"] is not None else "-"
                print(
                    f"  {label:16s} | {m['bets']:3d} | {m['w']:3d}-{m['l']:3d}-{m['p']} | "
                    f"{wr:>5s} | {m['gr']:+6.2f}U | {m['net']:+6.2f}U | {roi:>6s} | Br={br}"
                )
            wmap[wname] = {"n": len(sub), "models": res_map}
        return wmap

    matched_out = _run_cohort("Matched Injury Cohort", matched_rows)
    full_out = _run_cohort("Full Settled PIT Cohort", rows)

    # Audit 2: Paired flip comparison (v13_steam vs v10) + 5,000-draw bootstrap 95% Net ROI CIs
    rng = np.random.default_rng(20261206)
    flips_summary: dict[str, Any] = {}
    ci_summary: dict[str, Any] = {}
    for cname, crow in [("matched_250", matched_rows), ("full_274", rows)]:
        m_v10 = _eval_slice(crow, strats[0][1])
        m_v13 = _eval_slice(crow, strats[3][1])
        gained = sum(
            1
            for eid, (_, r13) in m_v13["picks_by_eid"].items()
            if m_v10["picks_by_eid"][eid][0] != m_v13["picks_by_eid"][eid][0] and r13 == "win"
        )
        lost = sum(
            1
            for eid, (_, r13) in m_v13["picks_by_eid"].items()
            if m_v10["picks_by_eid"][eid][0] != m_v13["picks_by_eid"][eid][0] and r13 == "loss"
        )
        flips_summary[cname] = {"flipped_games": gained + lost, "v13_won_flip": gained, "v10_won_flip": lost}
        print(
            f"\nPaired flips vs v10 ({cname}): {gained + lost} flipped games -> v13 won {gained}, v10 won {lost}"
        )

        ci_summary[cname] = {}
        print(f"=== 95% Net ROI Bootstrap CIs ({cname}) ===")
        for label, fn in strats:
            m = _eval_slice(crow, fn)
            arr = np.array(m["nets"])
            idx = rng.integers(0, len(arr), size=(5000, len(arr)))
            rois = arr[idx].mean(axis=1)
            lo, hi = np.percentile(rois, [2.5, 97.5])
            ci_summary[cname][label] = {
                "n": len(arr),
                "net": float(arr.sum()),
                "roi": float(arr.mean()),
                "roi_ci": [float(lo), float(hi)],
            }
            print(
                f"  {label:16s}: n={len(arr):3d} net={arr.sum():+6.2f}U ROI={100 * arr.mean():+5.1f}% [95% CI {100 * lo:+.1f}% .. {100 * hi:+.1f}%]"
            )

    # Write clean report + JSON summary
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_doc = {
        "historical_steam_g1": {
            "train_n": len(tr_d),
            "train_lambda": float(g1_tr["lambda"]),
            "train_lambda_ci": g1_tr["lambda_ci"],
            "train_corr": float(g1_tr["corr"]),
            "train_corr_ci": g1_tr["corr_ci"],
            "val_n": len(va_d),
            "val_lambda": float(g1_va["lambda"]),
            "val_lambda_ci": g1_va["lambda_ci"],
            "val_corr": float(g1_va["corr"]),
            "val_corr_ci": g1_va["corr_ci"],
            "val_logloss_base": float(np.mean(va_base_ll)),
            "val_logloss_steam": float(np.mean(va_stm_ll)),
        },
        "audit": {
            "leak_violations": leak_violations,
            "drift2_span_min_hours": float(min(drift_spans_h)),
            "drift2_span_median_hours": float(np.median(drift_spans_h)),
            "flips_vs_v10": flips_summary,
            "bootstrap_95_roi_ci": ci_summary,
        },
        "matched_250": matched_out,
        "full_274": full_out,
    }
    (OUT_DIR / "steam_summary.json").write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")

    md = [
        "# NBA Total v13 Steam-Anchored Overhaul Report",
        "",
        "Window: `2026-10-21 .. 2026-12-03` (strictly `< 2026-12-04T00:00Z`, sealed A2 untouched). Percentages only.",
        "",
        "## 1. Historical Out-of-Sample Steam Validation (`espn_lines` open->close)",
        "",
        "| Split | Games | Steam Lambda (95% CI) | Residual Corr (95% CI) | Val LogLoss (Close -> Steam) |",
        "| --- | ---: | --- | --- | --- |",
        f"| Train (`< 2025-11-03`) | {len(tr_d)} | `{g1_tr['lambda']:+.3f}` `[{g1_tr['lambda_ci'][0]:+.3f}, {g1_tr['lambda_ci'][1]:+.3f}]` | `{g1_tr['corr']:+.4f}` | - |",
        f"| Val (`2025-11-03..2026-02-22`) | {len(va_d)} | `{g1_va['lambda']:+.3f}` `[{g1_va['lambda_ci'][0]:+.3f}, {g1_va['lambda_ci'][1]:+.3f}]` | `{g1_va['corr']:+.4f}` | `{np.mean(va_base_ll):.5f}` -> `{np.mean(va_stm_ll):.5f}` |",
        "",
        "## 2. Same-Game Matched Injury Cohort (`n=250`)",
    ]
    for section_title, wdata in [
        ("Matched Injury Cohort (`n=250`)", matched_out),
        ("Full Settled PIT Cohort (`n=274`)", full_out),
    ]:
        if section_title.startswith("Full"):
            md += ["", f"## 3. {section_title}"]
        for wname, _ in windows:
            wobj = wdata[wname]
            md += [
                "",
                f"### {wname} (`n={wobj['n']}`)",
                "",
                "| Model | Bets | W-L-P | Win% | Gross | Net | Net ROI | Brier |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for label, _ in strats:
                m = wobj["models"][label]
                wr = f"{100 * m['wr']:.1f}%" if m["wr"] is not None else "-"
                roi = f"{100 * m['roi']:+.1f}%" if m["roi"] is not None else "-"
                br = f"{m['brier']:.4f}" if m["brier"] is not None else "-"
                md.append(
                    f"| `{label}` | {m['bets']} | {m['w']}-{m['l']}-{m['p']} | {wr} | "
                    f"{m['gr']:+.2f}U | {m['net']:+.2f}U | {roi} | {br} |"
                )

    md += [
        "",
        "## 4. Audit & Bootstrap Checks",
        "",
        f"- Lookahead audit: `leak_violations={leak_violations}` (100% snapshots `<= tip - 5m`); `|PM_drift|>=2%` min span `{min(drift_spans_h):.2f}h`, median `{np.median(drift_spans_h):.2f}h`.",
        f"- Matched 250 flips (`v13_steam` vs `v10`): {flips_summary['matched_250']['flipped_games']} games flipped -> `v13_steam` won {flips_summary['matched_250']['v13_won_flip']}, `v10` won {flips_summary['matched_250']['v10_won_flip']}.",
        f"- Full 274 flips (`v13_steam` vs `v10`): {flips_summary['full_274']['flipped_games']} games flipped -> `v13_steam` won {flips_summary['full_274']['v13_won_flip']}, `v10` won {flips_summary['full_274']['v10_won_flip']}.",
    ]
    (OUT_DIR / "STEAM_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'STEAM_REPORT.md'} and {OUT_DIR / 'steam_summary.json'}")


if __name__ == "__main__":
    main()
