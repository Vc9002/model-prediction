"""Test Levers 1-4 for NBA Total v12 strictly on Train -> Val -> 2026-27 Pre-Freeze (prod_anch parity)."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "nba_v10"))
sys.path.insert(0, str(REPO / "scripts" / "nba_research"))

from settled_common import attach, decision_book
from spread_c9_c10.models import C9Params
from tb_settled_replay import ask, finite, grade, load_games, load_snapshots, pnl

from model_prediction.features.nba_player_ratings import (
    HOLDOUT_START,
    BoxPrior,
    InjuryReportIndex,
    MinutesModel,
    PlayerLayerState,
    RatingParams,
    load_box_games,
)
from total_v12.models import AdaptiveBaselinePlayerState, TotalModelFit, collect_walk_rows
from total_v12.run_study import _load_closing_totals, replay_v91_totals

DATA = REPO / "data" / "research" / "nba_v10"
RUNTIME = Path("E:/model-prediction-runtime")
NORM = NormalDist()


def _phi(z: float) -> float:
    return NORM.cdf(z)


def main() -> None:
    summary = json.loads((REPO / "outputs/nba/total_v12/summary.json").read_text(encoding="utf-8"))
    lf = summary["linear_fits"]
    fit_ex = TotalModelFit(**{k: tuple(v) if k == "coef" else v for k, v in lf["v10_exavail"].items()})
    fit_av = TotalModelFit(**{k: tuple(v) if k == "coef" else v for k, v in lf["v10_avail"].items()})
    fit_b5 = TotalModelFit(**{k: tuple(v) if k == "coef" else v for k, v in lf["b5_avail"].items()})

    # Load spread closes too ( strictly < HOLDOUT_START ) for |spread| feature check
    spread_closes: dict[str, float] = {}
    with (DATA / "closing_lines/nba_closing_lines_2007_2026.jsonl").open(encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            if r["date"] < HOLDOUT_START and r.get("home_spread") is not None:
                spread_closes[str(r["event_id"])] = abs(float(r["home_spread"]))

    closes = _load_closing_totals()
    v91_all = replay_v91_totals("2024-01-29", HOLDOUT_START)
    artifact = json.loads((REPO / "config/models/research/nba-player-v10.json").read_text(encoding="utf-8"))
    mm = MinutesModel.from_dict(artifact["minutes_model"])
    fr = [float(x) for x in artifact["box_prior"]["365"]["fringe_rates"]]
    bp = BoxPrior.from_dict(artifact["box_prior"]["365"])
    box_hist = load_box_games(DATA / "player/box_games.jsonl")
    inj_hist = InjuryReportIndex.from_jsonl(DATA / "player/injury_index.jsonl")

    rows_v10 = collect_walk_rows(
        box_hist,
        PlayerLayerState(RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0), bp, mm, fringe_rates=fr),
        inj_hist,
        C9Params(),
        start="2024-01-29",
        end=HOLDOUT_START,
    )
    rows_b5 = collect_walk_rows(
        box_hist,
        AdaptiveBaselinePlayerState(
            RatingParams(365.0, (30.0,), (30.0,), prior_minutes=250.0), bp, mm, fringe_rates=fr
        ),
        inj_hist,
        C9Params(),
        start="2024-01-29",
        end=HOLDOUT_START,
    )
    by_b5 = {str(r["event_id"]): r for r in rows_b5}

    def build_dataset(d0: str, d1: str) -> list[dict]:
        out = []
        for rv in rows_v10:
            d = rv["date"]
            if not (d0 <= d < d1):
                continue
            eid = str(rv["event_id"])
            lt = closes.get(eid)
            v91r = v91_all.get(eid)
            rb5 = by_b5.get(eid)
            if lt is None or v91r is None or rb5 is None:
                continue
            va = fit_av.predict(rv, "v10_avail")
            ve = fit_ex.predict(rv, "v10_exavail")
            vb5 = fit_b5.predict(rb5, "v10_avail")
            vb5_ex = fit_ex.predict(rb5, "v10_exavail")
            if va is None or ve is None or vb5 is None or vb5_ex is None:
                continue
            act = float(rv["home_score"] + rv["away_score"])
            v91m = float(v91r["v91_mean"])
            poss_v91 = float(v91r.get("est_possessions") or 98.0)
            b2b_cnt = float(int(bool(rv["home_b2b"])) + int(bool(rv["away_b2b"])))
            t34_cnt = float(int(bool(rv["home_3in4"])) + int(bool(rv["away_3in4"])))
            out.append(
                {
                    "eid": eid,
                    "date": d,
                    "act": act,
                    "close": lt,
                    "v9_1": v91m,
                    "v10_avail": va,
                    "av_delta": va - ve,
                    "b5_avail": vb5,
                    "b5_av_delta": vb5 - vb5_ex,
                    "poss_v91": poss_v91,
                    "poss_v10": float(rv["poss_hat"]),
                    "b2b_cnt": b2b_cnt,
                    "t34_cnt": t34_cnt,
                    "abs_sp": spread_closes.get(eid, 5.0),
                    "x_vec": [
                        v91m - lt,
                        vb5 - lt,
                        va - ve,
                        b2b_cnt,
                        t34_cnt,
                        float(rv["poss_hat"]) - float(rb5["pace_base"]),
                        poss_v91 - 98.5,
                        spread_closes.get(eid, 5.0),
                    ],
                }
            )
        return out

    tr_ds = build_dataset("2024-01-29", "2025-11-03")
    va_ds = build_dataset("2025-11-03", "2026-02-23")

    # Fit L2 logistic regressions strictly on tr_ds (decided only)
    tr_dec = [r for r in tr_ds if r["act"] != r["close"]]
    va_dec = [r for r in va_ds if r["act"] != r["close"]]
    X_tr = np.array([r["x_vec"] for r in tr_dec], float)
    y_tr = np.array([1 if r["act"] > r["close"] else 0 for r in tr_dec], int)
    X_va = np.array([r["x_vec"] for r in va_dec], float)
    y_va = np.array([1 if r["act"] > r["close"] else 0 for r in va_dec], int)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_va_s = scaler.transform(X_va)

    print(f"=== Lever 4: Logistic Classifier P(actual > close) on Validation (n={len(va_dec)}) ===")
    clfs = {}
    for c_val in (0.005, 0.02, 0.1, 0.5):
        clf = LogisticRegression(C=c_val, max_iter=500).fit(X_tr_s, y_tr)
        clfs[c_val] = clf
        p_tr = clf.predict_proba(X_tr_s)[:, 1]
        p_va = clf.predict_proba(X_va_s)[:, 1]
        acc_tr = float(np.mean((p_tr >= 0.5) == y_tr))
        acc_va = float(np.mean((p_va >= 0.5) == y_va))
        br_va = float(np.mean((p_va - y_va) ** 2))
        ll_va = float(
            -np.mean(
                y_va * np.log(np.clip(p_va, 1e-6, 1 - 1e-6))
                + (1 - y_va) * np.log(np.clip(1 - p_va, 1e-6, 1 - 1e-6))
            )
        )
        print(
            f"  LogReg C={c_val:5.3f}: train_acc={100 * acc_tr:.2f}% | val_acc={100 * acc_va:.2f}% | val_Brier={br_va:.4f} | val_LL={ll_va:.4f} | over%={100 * np.mean(p_va >= 0.5):.1f}%"
        )
    print("  Feature coefs (C=0.02):", np.round(clfs[0.02].coef_[0], 4))

    # Also test LogReg WITHOUT intercept or with v9_1/b5/av_delta only
    print(f"\n=== Lever 2: Validation Sigma Calibration around close (n={len(va_dec)}) ===")
    act_va = np.array([r["act"] for r in va_dec], float)
    clo_va = np.array([r["close"] for r in va_dec], float)
    for sig_val in (17.615, 17.844, 18.08, 18.40, 18.80, 19.20):
        # Evaluate log-score of N(close, sigma) on actual total, plus Brier at +/- 1, 2, 4 offsets
        z = (act_va - clo_va) / sig_val
        nll = float(np.mean(0.5 * z**2 + math.log(sig_val) + 0.5 * math.log(2 * math.pi)))
        briers = []
        for off in (-6.0, -3.0, 3.0, 6.0):
            p_ov = np.array([1.0 - _phi(((c + off) - c) / sig_val) for c in clo_va])
            y_ov = (act_va > (clo_va + off)).astype(float)
            briers.append(np.mean((p_ov - y_ov) ** 2))
        print(f"  sigma={sig_val:6.3f}: Gaussian NLL={nll:.4f} | offset_Brier={np.mean(briers):.4f}")

    # Test unbiased v91 + 0.5*av_delta on Train & Val
    for name, fn in [
        ("v9_1", lambda r: r["v9_1"]),
        ("v91 + 0.5*av_delta", lambda r: r["v9_1"] + 0.5 * r["av_delta"]),
        ("v91 + 0.35*av_delta", lambda r: r["v9_1"] + 0.35 * r["av_delta"]),
        ("0.5*v91 + 0.5*b5_avail", lambda r: 0.5 * r["v9_1"] + 0.5 * r["b5_avail"]),
        ("0.7*v91 + 0.3*b5_avail", lambda r: 0.7 * r["v9_1"] + 0.3 * r["b5_avail"]),
    ]:
        for tag, ds in [("TRAIN", tr_dec), ("VAL", va_dec)]:
            preds = np.array([fn(r) for r in ds], float)
            acts = np.array([r["act"] for r in ds], float)
            clos = np.array([r["close"] for r in ds], float)
            rmse = float(np.sqrt(np.mean((preds - acts) ** 2)))
            acc = float(np.mean((preds >= clos) == (acts > clos)))
            ov = float(np.mean(preds >= clos))
            if tag == "TRAIN":
                tr_str = f"TR rmse={rmse:.3f} tb={100 * acc:.2f}% ov={100 * ov:.1f}%"
            else:
                print(f"  {name:24s}: {tr_str} | VA rmse={rmse:.3f} tb={100 * acc:.2f}% ov={100 * ov:.1f}%")

    # Also replay 2026-27 under prod_anch parity with sigma sensitivity, v91+0.5*av, 0.7v91+0.3b5, and edge thresholds
    with (REPO / "outputs/nba/total_v12/replay_rows.csv").open(encoding="utf-8") as rf:
        rows_27 = list(csv.DictReader(rf))
    backfill = {}
    with (DATA / "espn_odds/espn_lines.jsonl").open(encoding="utf-8") as h:
        for line in h:
            d = json.loads(line)
            backfill[str(d["event_id"])] = d
    ledger_games = load_games(RUNTIME / "ledgers/ledgers.db")
    snaps = load_snapshots(RUNTIME)
    attach(ledger_games, snaps)

    print("\n=== 2026-27 Pre-Freeze Paired PM (prod_anch parity) ===")
    paired = []
    for r in rows_27:
        if not r["v9_1"] or not r["v10_avail"] or not r["v10_exavail"] or not r["b5_avail"]:
            continue
        eid = r["event_id"]
        lg = ledger_games.get(eid)
        if not lg or lg.get("slug") not in snaps:
            continue
        book = decision_book(snaps[lg["slug"]], lg["tip"])
        tot_q = [q for q in book if q.get("market_type") == "total" and finite(q.get("line")) is not None]
        if not tot_q:
            continue
        bf = backfill.get(eid, {}).get("selected") or {}
        ref_line = (
            float(r["espn_total_line"])
            if r["espn_source"] == "espn_pretip_consensus"
            else (finite(bf.get("close_total")) or float(r["espn_total_line"] or 225.0))
        )
        q = min(tot_q, key=lambda x: (abs(float(x["line"]) - ref_line), abs(ask(x["long"]) - 0.5)))
        c_line = float(q["line"])
        ask_o, ask_u = ask(q["long"]), ask(q["short"])
        bid_o = finite((q.get("long") or {}).get("bid")) or ask_o
        bid_u = finite((q.get("short") or {}).get("bid")) or ask_u
        pm_mo, pm_mu = 0.5 * (bid_o + ask_o), 0.5 * (bid_u + ask_u)
        pm_fair_o = pm_mo / (pm_mo + pm_mu) if (pm_mo + pm_mu) > 0 else 0.5
        is_live = r["espn_source"] == "espn_pretip_consensus"
        prod_anch = (
            float(r["anchor_line"])
            if is_live
            else (c_line - 17.615 * NORM.inv_cdf(max(0.01, min(0.99, 1.0 - pm_fair_o))))
        )
        v91 = float(r["v9_1"])
        av_d = float(r["v10_avail"]) - float(r["v10_exavail"])
        b5 = float(r["b5_avail"])
        paired.append(
            {
                "date": r["date"],
                "lg": lg,
                "c_line": c_line,
                "ask_o": ask_o,
                "ask_u": ask_u,
                "prod_anch": prod_anch,
                "is_live": is_live,
                "v9_1": v91,
                "v10_avail": float(r["v10_avail"]),
                "b5_avail": b5,
                "v91_plus_05av": v91 + 0.5 * av_d,
                "mix_70_30": 0.7 * v91 + 0.3 * b5,
            }
        )

    for wname, wstart in (
        ("FULL", "2026-10-20"),
        ("30d", "2026-11-04"),
        ("15d", "2026-11-19"),
        ("7d", "2026-11-27"),
        ("5d", "2026-11-29"),
    ):
        sub = [x for x in paired if x["date"] >= wstart]
        print(f"\n-- Window {wname} (n={len(sub)}) --")
        for tb, sig_use, min_ge, min_ne in (
            ("v9_1", 17.615, -1.0, -1.0),
            ("v10_avail", 17.844, -1.0, -1.0),
            ("b5_avail", 18.080, -1.0, -1.0),
            ("v91_plus_05av", 18.080, -1.0, -1.0),
            ("mix_70_30", 18.080, -1.0, -1.0),
            ("v9_1", 18.080, -1.0, -1.0),
            ("v9_1", 18.080, 0.0, -1.0),
            ("v9_1", 18.080, -1.0, 0.0),
        ):
            w = l = 0
            net = gr = 0.0
            briers = []
            for x in sub:
                p_o = 1.0 - _phi((x["c_line"] - x["prod_anch"]) / sig_use)
                po = (x[tb] >= x["c_line"]) if abs(p_o - 0.5) < 1e-9 else (p_o > 0.5)
                prob = p_o if po else 1.0 - p_o
                a = x["ask_o"] if po else x["ask_u"]
                fee = 0.06 * a * (1 - a)
                if (prob - a) < min_ge or (prob - a - fee) < min_ne:
                    continue
                res = grade(x["lg"], "total", {"team": "over" if po else "under", "line": x["c_line"]})
                if res == "win":
                    w += 1
                elif res == "loss":
                    l += 1
                gr += pnl(res, a)
                net += pnl(res, min(0.999, a + fee))
                if res != "push":
                    briers.append((prob - (1.0 if res == "win" else 0.0)) ** 2)
            n = w + l
            wr = f"{100 * w / n:.1f}%" if n else "-"
            br = f"{np.mean(briers):.4f}" if briers else "-"
            tag = f"{tb} sig={sig_use:.2f} ge>={min_ge:.2f} ne>={min_ne:.2f}"
            print(f"  {tag:42s}: n={n:3d} ({w:3d}-{l:2d}) {wr:>6s} gr={gr:+6.2f} net={net:+6.2f} Brier={br}")


if __name__ == "__main__":
    main()
