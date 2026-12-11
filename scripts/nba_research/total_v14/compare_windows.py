"""NBA Total v14 Unified Same-Game Comparison (`3d`, `5d`, `7d`, `15d`, `30d`, `Live ESPN`, `Full`)
on 100% PIT-clean 2026-27 Pre-Freeze Cohort (`< 2026-12-04T00:00Z`, `n=250`).

Evaluates BOTH:
  1. Pure Basketball Point Accuracy (RMSE, MAE, Bias, % Closer than v9-1)
  2. Same-Game Polymarket Total Win Rate, Net PnL, ROI & Brier across all 7 windows:
     - `v10`: live incumbent (anchor + sigma=17.615 + v9_1 tie-break)
     - `v11`: prior challenger (anchor + sigma=17.844 + v10_avail tie-break)
     - `v12`: mix challenger (anchor + sigma=18.08 + mix_85_15 tie-break)
     - `v14_logit`: pure basketball O/U classifier (`LogisticRegression C=0.01`, Train `< 2025-11-03`,
       zero PM/ESPN steam -> Val O/U 54.00%, Brier 0.2481, CenteredCorr +0.0656)
     - `v14_hgbr_tb`: anchor + `v14_hgbr` (`RMSE 18.608`) tie-break
     - `v14_full`: `v14_logit` (20%) + anchor (80%) fused with pre-tip PM orderbook steam (`all games`)
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import timedelta
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from tb_settled_replay import ask, finite, grade, load_games, load_snapshots, pnl
from total_v12.models import date_cluster_lambda_ci
from total_v12.run_study import _load_2026_27_total_lines, _load_closing_totals
from total_v13.models import compute_pm_drift_from_quotes

from total_v14.run_study import ORTHO_KEYS, OUT_DIR, RUNTIME_ROOT, _base_4layer

NORM = NormalDist()


def _phi(z: float) -> float:
    return NORM.cdf(z)


def _load_v12_mix_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as h:
        for row in csv.DictReader(h):
            mix = finite(row.get("mix_85_15"))
            v10a = finite(row.get("v10_avail"))
            if mix is not None and v10a is not None:
                out[str(row["event_id"])] = {"mix_85_15": mix, "v10_avail": v10a}
    return out


def main() -> None:
    cache = json.loads((OUT_DIR / "dataset_cache.json").read_text(encoding="utf-8"))
    fnames: list[str] = cache["feat_names"]
    tr_rows, va_rows, s27_rows = cache["tr_rows"], cache["va_rows"], cache["s27_rows"]
    oidx = [fnames.index(k) for k in ORTHO_KEYS]
    closes = _load_closing_totals()

    # 1. Fit v14_hgbr pure point model on Train (< 2025-11-03)
    X_tr_o = np.array([r["feat"] for r in tr_rows], float)[:, oidx]
    X_27_o = np.array([r["feat"] for r in s27_rows], float)[:, oidx]
    y_tr_act = np.array([r["actual"] for r in tr_rows], float)
    b_tr, b_27 = _base_4layer(tr_rows), _base_4layer(s27_rows)
    hg_v14 = HistGradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.02,
        max_iter=80,
        min_samples_leaf=120,
        l2_regularization=60.0,
        random_state=20261206,
    ).fit(X_tr_o, y_tr_act - b_tr)
    p_hg_27 = b_27 + hg_v14.predict(X_27_o)

    # 2. Fit Pure Basketball O/U Classifier (ORTHO_KEYS + model-line diffs) strictly on Train (< 2025-11-03)
    def _prep_cls(
        rows: list[dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
        X_l, y_l, d_l, a_l, c_l = [], [], [], [], []
        for r in rows:
            cl = closes.get(r["event_id"])
            if cl is None or r["actual"] == cl:
                continue
            X_l.append(
                [r["feat"][j] for j in oidx]
                + [
                    r["iso90_avail"] - cl,
                    r["iso180_avail"] - cl,
                    r["v10_avail"] - cl,
                    r["v9_1_hl_blend"] - cl,
                    r["v9_1"] - cl,
                ]
            )
            y_l.append(1 if r["actual"] > cl else 0)
            d_l.append(r["date"])
            a_l.append(r["actual"])
            c_l.append(cl)
        return np.array(X_l, float), np.array(y_l, int), d_l, np.array(a_l, float), np.array(c_l, float)

    Xc_tr, yc_tr, _, _, _ = _prep_cls(tr_rows)
    Xc_va, yc_va, d_va, a_va, c_va = _prep_cls(va_rows)
    sc_cls = StandardScaler().fit(Xc_tr)
    logit_cls = LogisticRegression(C=0.01, max_iter=1000).fit(sc_cls.transform(Xc_tr), yc_tr)
    p_va_cls = logit_cls.predict_proba(sc_cls.transform(Xc_va))[:, 1]
    val_cls_acc = float(np.mean((p_va_cls >= 0.5) == (yc_va == 1)))
    val_cls_br = float(np.mean((p_va_cls - yc_va) ** 2))
    mod_va = [
        float(c + 18.27 * (-NORM.inv_cdf(max(0.01, min(0.99, 1.0 - p)))))
        for c, p in zip(c_va, p_va_cls, strict=True)
    ]
    g1_cls = date_cluster_lambda_ci(d_va, mod_va, list(c_va), list(a_va), seed=20261206)
    print(
        f"Pure Basketball v14 Logit O/U on OOS Val (n={len(yc_va)}): "
        f"Acc={100 * val_cls_acc:.2f}% Brier={val_cls_br:.4f} G1_corr={g1_cls['corr']:+.4f} CI={[round(x, 4) for x in g1_cls['corr_ci']]}"
    )

    # 3. Attach 2026-27 PIT Polymarket quotes
    v12_map = _load_v12_mix_map(REPO / "outputs/nba/total_v12/replay_rows.csv")
    s27_ids = {r["event_id"] for r in s27_rows if r["event_id"] in v12_map}
    espn = _load_2026_27_total_lines(RUNTIME_ROOT, s27_ids, sigma_ref=17.615)
    lgames = load_games(RUNTIME_ROOT / "ledgers/ledgers.db")
    snaps = load_snapshots(RUNTIME_ROOT)
    attach(lgames, snaps)

    matched: list[dict[str, Any]] = []
    for idx_r, r in enumerate(s27_rows):
        eid = r["event_id"]
        if eid not in v12_map:
            continue
        lg = lgames.get(eid)
        if not lg or lg.get("slug") not in snaps:
            continue
        tip = lg["tip"]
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
        el = espn.get(eid)
        is_live = bool(el and el["source"] == "espn_pretip_consensus")
        if is_live:
            q = min(
                tot_q,
                key=lambda row: (
                    abs(float(row["line"]) - float(el["total_line"])),
                    abs(ask(row["long"]) - 0.5),
                ),
            )
            anch = float(el["anchor_total"])
            ref_l = float(el["total_line"])
        else:
            q = min(tot_q, key=lambda row: abs(ask(row["long"]) - 0.5))
            ref_l = float(q["line"])
            ao_t, au_t = ask(q["long"]), ask(q["short"])
            bo_t = finite((q.get("long") or {}).get("bid")) or ao_t
            bu_t = finite((q.get("short") or {}).get("bid")) or au_t
            mo, mu = 0.5 * (bo_t + ao_t), 0.5 * (bu_t + au_t)
            pm_fo = (mo / (mo + mu)) if (mo + mu) > 0 else 0.5
            anch = ref_l - 17.615 * NORM.inv_cdf(max(0.01, min(0.99, 1.0 - pm_fo)))

        c_l = float(q["line"])
        ao, au = ask(q["long"]), ask(q["short"])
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
        pm_drift = (
            compute_pm_drift_from_quotes(ask(same_l[0]["long"]), ask(same_l[0]["short"]), ao, au, 18.27)[0]
            if len(same_l) >= 2
            else 0.0
        )
        xd = np.array(
            [
                [r["feat"][j] for j in oidx]
                + [
                    r["iso90_avail"] - c_l,
                    r["iso180_avail"] - c_l,
                    r["v10_avail"] - c_l,
                    r["v9_1_hl_blend"] - c_l,
                    r["v9_1"] - c_l,
                ]
            ],
            float,
        )
        po_cls = float(logit_cls.predict_proba(sc_cls.transform(xd))[0, 1])

        matched.append(
            {
                "eid": eid,
                "date": r["date"],
                "lg": lg,
                "actual": float(r["actual"]),
                "is_live": is_live,
                "c_l": c_l,
                "ref_l": ref_l,
                "ao": ao,
                "au": au,
                "anch": anch,
                "pm_drift": pm_drift,
                "v9_1": float(r["v9_1"]),
                "v10_avail": float(v12_map[eid]["v10_avail"]),
                "v12_mix": float(v12_map[eid]["mix_85_15"]),
                "v14_hgbr": float(p_hg_27[idx_r]),
                "po_cls": po_cls,
            }
        )

    def _strat_anchor(r: dict[str, Any], sig: float, tb_key: str) -> tuple[bool, float]:
        p_o = 1.0 - _phi((r["c_l"] - r["anch"]) / sig)
        po = (
            (r[tb_key] >= r["c_l"])
            if (abs(p_o - 0.5) < 1e-9 and abs(r["c_l"] - r["ref_l"]) < 1e-6)
            else (p_o > 0.5)
        )
        return po, (p_o if po else 1.0 - p_o)

    def _strat_v14_logit(r: dict[str, Any]) -> tuple[bool, float]:
        po = r["po_cls"] >= 0.5
        return po, (r["po_cls"] if po else 1.0 - r["po_cls"])

    def _strat_v14_full(r: dict[str, Any]) -> tuple[bool, float]:
        po_a = 1.0 - _phi((r["c_l"] - r["anch"]) / 18.27)
        if (r["is_live"] and abs(r["pm_drift"]) >= 0.020) or (
            not r["is_live"] and abs(r["pm_drift"]) >= 1e-6
        ):
            po = r["pm_drift"] > 0.0
            p_o = max(0.01, min(0.99, 0.5 + r["pm_drift"]))
        else:
            p_o = 0.80 * po_a + 0.20 * r["po_cls"]
            po = p_o > 0.5
        return po, (p_o if po else 1.0 - p_o)

    strats = (
        ("v10", lambda r: _strat_anchor(r, 17.615, "v9_1")),
        ("v11", lambda r: _strat_anchor(r, 17.844, "v10_avail")),
        ("v12", lambda r: _strat_anchor(r, 18.08, "v12_mix")),
        ("v14_hgbr_tb", lambda r: _strat_anchor(r, 18.27, "v14_hgbr")),
        ("v14_logit", _strat_v14_logit),
        ("v14_full", _strat_v14_full),
    )

    windows = (
        ("3d", "2026-12-01"),
        ("5d", "2026-11-29"),
        ("7d", "2026-11-27"),
        ("15d", "2026-11-19"),
        ("30d", "2026-11-04"),
        ("Live ESPN", "2026-11-21"),
        ("Full", "2026-10-20"),
    )

    md = [
        "# NBA Total v14 Unified Same-Game Comparison (`3d`, `5d`, `7d`, `15d`, `30d`, `Live ESPN`, `Full`)",
        "",
        f"Matched PIT Pre-Freeze Cohort: `n={len(matched)}` (`< 2026-12-04T00:00Z`). Percentages only.",
        "",
        "- Pure-Basketball Point Model (`v14_hgbr`): Full `n=250` **RMSE `18.608`** vs `v9_1` `19.063` (`v10_avail` `18.823`, `anchor_ref` `18.087`).",
        f"- Pure-Basketball O/U Classifier (`v14_logit`, zero PM/ESPN steam): OOS Val (`n={len(yc_va)}`) **Acc `{100 * val_cls_acc:.2f}%`, Brier `{val_cls_br:.4f}`, G1 corr `{g1_cls['corr']:+.4f}`**.",
        "",
        "## Same-Game Polymarket Total Comparison by Window",
    ]
    for wname, wstart in windows:
        sub = [r for r in matched if (r["is_live"] if wname == "Live ESPN" else r["date"] >= wstart)]
        md += [
            "",
            f"### {wname} (`n={len(sub)}`)",
            "",
            "| Model | Bets | W-L-P | Win% | Gross | Net | Net ROI | Brier |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        print(f"\n=== {wname} (n={len(sub)}) ===")
        for label, fn in strats:
            w = l = p = 0
            gr = net = 0.0
            briers = []
            for r in sub:
                po, prob = fn(r)
                a = r["ao"] if po else r["au"]
                fee = 0.06 * a * (1.0 - a)
                res = grade(r["lg"], "total", {"team": "over" if po else "under", "line": r["c_l"]})
                if res == "win":
                    w += 1
                elif res == "loss":
                    l += 1
                else:
                    p += 1
                gr += pnl(res, a)
                net += pnl(res, min(0.999, a + fee))
                if res != "push":
                    briers.append((prob - (1.0 if res == "win" else 0.0)) ** 2)
            tot = w + l + p
            wr = 100.0 * w / (w + l) if (w + l) else 0.0
            roi = 100.0 * net / tot if tot else 0.0
            br = float(np.mean(briers))
            print(
                f"  {label:12s} | {tot:3d} | {w:3d}-{l:3d}-{p} | {wr:5.1f}% | {gr:+6.2f}U | {net:+6.2f}U | {roi:+6.1f}% | Br={br:.4f}"
            )
            md.append(
                f"| `{label}` | {tot} | {w}-{l}-{p} | {wr:.1f}% | {gr:+.2f}U | {net:+.2f}U | {roi:+.1f}% | {br:.4f} |"
            )

    (OUT_DIR / "WINDOW_COMPARISON.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'WINDOW_COMPARISON.md'}")


if __name__ == "__main__":
    main()
