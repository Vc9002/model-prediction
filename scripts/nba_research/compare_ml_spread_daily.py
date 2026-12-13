"""Same-game, day-by-day, and game-by-game comparison for NBA Moneyline & Spread.

Compares exact frozen artifacts on identical S27 games (`2026-10-20 .. 2026-12-12`):
  - Moneyline (n=295): `nba-elo-trend-lr-v5` (old) vs `nba-elo-logit-v11` vs `nba-ml-v13` (new) vs `pm_mid`
  - Spread    (n=308): `nba-anchor-v12-spread` (old) vs `v10_avail` vs `ATS_Res_Ridge` vs `nba-spread-v13` (new) vs `pm_mid`

All prices/probabilities in percentages (`%`) and cents (`¢`) ONLY. Fee = `0.06 * p * (1 - p)`.
Writes full report to `outputs/nba/SAME_GAME_ML_SPREAD_COMPARISON.md` and prints concise summaries.

Usage:
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe scripts/nba_research/compare_ml_spread_daily.py
"""

from __future__ import annotations

import json
import pickle
import re
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ML_CACHE = REPO / "outputs" / "nba" / "ml_v13" / "dataset_cache.pkl"
SP_CACHE = REPO / "outputs" / "nba" / "spread_v13" / "dataset_cache.pkl"
ML_V13_ART = REPO / "config" / "models" / "nba-ml-v13.json"
SP_V13_ART = REPO / "config" / "models" / "research" / "nba-spread-v13.json"
SP_V13_PREDS = REPO / "outputs" / "nba" / "spread_v13" / "s27_model_preds.json"
OUT_MD = REPO / "outputs" / "nba" / "SAME_GAME_ML_SPREAD_COMPARISON.md"
OUT_JSON = REPO / "outputs" / "nba" / "same_game_ml_spread_summary.json"

FEE_COEFF = 0.06
NORM = NormalDist()


def _expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def _norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    return np.array([NORM.cdf(float(x)) for x in z], dtype=float)


def _pm_trade(
    p_home: float, ask_h: float, ask_a: float, y_home: float, *, mode: str, tb_home: float | None = None
) -> dict[str, Any]:
    if mode == "maj":
        if abs(p_home - 0.5) < 1e-12 and tb_home is not None:
            pick_h = tb_home >= 0.5
        else:
            pick_h = p_home >= 0.5
    elif mode == "ev":
        eh = p_home - ask_h - FEE_COEFF * ask_h * (1.0 - ask_h)
        ea = (1.0 - p_home) - ask_a - FEE_COEFF * ask_a * (1.0 - ask_a)
        pick_h = eh >= ea
    else:
        raise ValueError(mode)

    p_sel = p_home if pick_h else (1.0 - p_home)
    ask_sel = ask_h if pick_h else ask_a
    y_sel = 1.0 if ((y_home > 0.5 and pick_h) or (y_home < 0.5 and not pick_h)) else 0.0
    raw_edge = p_sel - ask_sel
    fee = FEE_COEFF * ask_sel * (1.0 - ask_sel)
    net_edge = raw_edge - fee
    net_cost = min(0.999, ask_sel + fee)
    net_pnl = ((1.0 - net_cost) / net_cost) if y_sel > 0.5 else -1.0
    return {
        "pick_h": pick_h,
        "p_sel": float(p_sel),
        "ask_sel": float(ask_sel),
        "y_sel": float(y_sel),
        "raw_edge": float(raw_edge),
        "net_edge": float(net_edge),
        "net_pnl": float(net_pnl),
    }


def _agg_trades(
    trades: list[dict[str, Any]], min_raw: float | None = None, min_net: float | None = None
) -> dict[str, Any]:
    sub = trades
    if min_raw is not None:
        sub = [t for t in sub if t["raw_edge"] >= min_raw]
    if min_net is not None:
        sub = [t for t in sub if t["net_edge"] >= min_net]
    if not sub:
        return {"n": 0, "w": 0, "l": 0, "wp": 0.0, "net": 0.0, "roi": 0.0}
    w = sum(1 for t in sub if t["y_sel"] > 0.5)
    l = len(sub) - w
    net = float(sum(t["net_pnl"] for t in sub))
    return {"n": len(sub), "w": w, "l": l, "wp": w / len(sub), "net": net, "roi": net / len(sub)}


def _score_ml() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = pickle.loads(ML_CACHE.read_bytes())["rows"]
    art = json.loads(ML_V13_ART.read_text(encoding="utf-8"))
    fnames = art["features"]
    par = art["parameters"]
    mu, sd, coef, inter = (
        np.array(par["scaler_mean"], float),
        np.array(par["scaler_scale"], float),
        np.array(par["coef"], float),
        float(par["intercept"]),
    )

    paired = [
        r
        for r in rows
        if r["date"] >= "2026-10-20"
        and (r.get("baselines") or {}).get("v5") is not None
        and (r.get("baselines") or {}).get("v11") is not None
        and (r.get("market") or {}).get("live", {}).get("ha") is not None
        and (r.get("market") or {}).get("live", {}).get("aa") is not None
    ]
    X = np.array([[float(r["pure"][k]) for k in fnames] for r in paired], float)
    p13 = _expit(((X - mu) / sd) @ coef + inter)

    game_records = []
    for i, r in enumerate(paired):
        lv = r["market"]["live"]
        p_v5 = float(r["baselines"]["v5"])
        p_v11 = float(r["baselines"]["v11"])
        p_mid = float(lv["pm_mid"])
        p_13 = float(p13[i])
        ah, aa = float(lv["ha"]), float(lv["aa"])
        yh = float(r["y"])

        rec = {
            "date": r["date"],
            "event_id": r["event_id"],
            "away": r["away_team"],
            "home": r["home_team"],
            "score": f"{r['away_score']}-{r['home_score']}",
            "winner": "home" if yh > 0.5 else "away",
            "y": yh,
            "ah": ah,
            "aa": aa,
            "pm_mid": p_mid,
            "probs": {"v5": p_v5, "v11": p_v11, "nba-ml-v13": p_13, "pm_mid": p_mid},
            "maj": {
                "v5": _pm_trade(p_v5, ah, aa, yh, mode="maj"),
                "v11": _pm_trade(p_v11, ah, aa, yh, mode="maj"),
                "nba-ml-v13": _pm_trade(p_13, ah, aa, yh, mode="maj"),
                "pm_mid": _pm_trade(p_mid, ah, aa, yh, mode="maj"),
            },
            "ev": {
                "v5": _pm_trade(p_v5, ah, aa, yh, mode="ev"),
                "v11": _pm_trade(p_v11, ah, aa, yh, mode="ev"),
                "nba-ml-v13": _pm_trade(p_13, ah, aa, yh, mode="ev"),
                "pm_mid": _pm_trade(p_mid, ah, aa, yh, mode="ev"),
            },
        }
        game_records.append(rec)

    summary = {}
    for m in ("v5", "v11", "nba-ml-v13", "pm_mid"):
        probs = np.clip([g["probs"][m] for g in game_records], 1e-6, 1.0 - 1e-6)
        ys = np.array([g["y"] for g in game_records], float)
        wc = float(np.mean((probs >= 0.5) == (ys > 0.5)))
        brier = float(np.mean((probs - ys) ** 2))
        ll = float(-np.mean(ys * np.log(probs) + (1.0 - ys) * np.log(1.0 - probs)))
        summary[m] = {
            "n": len(game_records),
            "wc": wc,
            "brier": brier,
            "ll": ll,
            "maj_all": _agg_trades([g["maj"][m] for g in game_records]),
            "ev_all": _agg_trades([g["ev"][m] for g in game_records]),
            "ev_net_ge_0": _agg_trades([g["ev"][m] for g in game_records], min_net=0.0),
            "ev_raw_ge_5": _agg_trades([g["ev"][m] for g in game_records], min_raw=0.05),
        }
    return game_records, summary


def _score_spread() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = pickle.loads(SP_CACHE.read_bytes())["rows"]
    art = json.loads(SP_V13_ART.read_text(encoding="utf-8"))

    paired = [r for r in rows if r["date"] >= "2026-10-20" and r.get("spread_mkt") is not None]

    # Pure core 6
    p6_cfg = art["pure_margin_6"]
    X6 = np.array([[float(r["pure"][k]) for k in p6_cfg["features"]] for r in paired], float)
    m6 = ((X6 - np.array(p6_cfg["scaler_mean"])) / np.array(p6_cfg["scaler_scale"])) @ np.array(
        p6_cfg["coef"]
    ) + float(p6_cfg["intercept"])

    # Pure full
    pf_cfg = art["pure_margin_full"]
    XF = np.array([[float(r["pure"][k]) for k in pf_cfg["features"]] for r in paired], float)
    mF = ((XF - np.array(pf_cfg["scaler_mean"])) / np.array(pf_cfg["scaler_scale"])) @ np.array(
        pf_cfg["coef"]
    ) + float(pf_cfg["intercept"])

    # Volatility
    sig_cfg = art["volatility_model"]
    Xsig = np.array(
        [
            [
                abs(float(m6[i])),
                max(0.0, abs(float(m6[i])) - 8.0),
                float(r["pure"]["pace_mean_f"]),
                float(r["pure"]["u_sum"]),
                float(r["pure"]["b2b_h"]) + float(r["pure"]["b2b_a"]),
                float(r["pure"]["repl_sum"]),
            ]
            for i, r in enumerate(paired)
        ],
        float,
    )
    sig_dyn = np.clip(
        float(sig_cfg["scale"])
        * np.exp(
            ((Xsig - np.array(sig_cfg["scaler_mean"])) / np.array(sig_cfg["scaler_scale"]))
            @ np.array(sig_cfg["coef"])
            + float(sig_cfg["intercept"])
        ),
        float(sig_cfg["min_sigma"]),
        float(sig_cfg["max_sigma"]),
    )

    # ATS matrix matching art["ats_models"]["features"]
    s27_preds = json.loads(SP_V13_PREDS.read_text(encoding="utf-8"))
    ats_cfg = art["ats_models"]
    lines = np.array([float(r["spread_mkt"]["threshold_home_margin"]) for r in paired], float)
    ortho_names = ats_cfg["features"][11:]
    Xats = np.array(
        [
            [
                float(m6[i]) - float(lines[i]),
                float(mF[i]) - float(lines[i]),
                float(s27_preds[str(r["event_id"])]["p_blend_margin"]) - float(lines[i]),
                float(r["pure"]["m_v10"]) - float(lines[i]),
                float(r["pure"]["m_c9"]) - float(lines[i]),
                float(r["pure"]["m_c10"]) - float(lines[i]),
                float(r["pure"]["m_90"]) - float(lines[i]),
                float(r["pure"]["m_exavail"]) - float(lines[i]),
                float(r["pure"]["warm_elo_mid_logit"]) * 6.5 - float(lines[i]),
                abs(float(lines[i])),
                1.0 if r.get("is_playoff") else 0.0,
                *[float(r["pure"][k]) for k in ortho_names],
            ]
            for i, r in enumerate(paired)
        ],
        float,
    )
    Xats_z = (Xats - np.array(ats_cfg["scaler_mean"])) / np.array(ats_cfg["scaler_scale"])
    rr = ats_cfg["res_ridge"]
    res_pred = Xats_z @ np.array(rr["coef"]) + float(rr["intercept"])
    l2 = ats_cfg["l2_c02"]
    p_cls = _expit(Xats_z @ np.array(l2["coef"]) + float(l2["intercept"]))

    p_r6_dyn = _norm_cdf_vec((m6 - lines) / sig_dyn)
    p_res = _norm_cdf_vec(res_pred / sig_dyn)
    ew = art["ensemble_weights"]
    p_v13 = (
        float(ew["p_ridge_6_dyn"]) * p_r6_dyn
        + float(ew["ats_res_ridge"]) * p_res
        + float(ew["ats_l2_c02"]) * p_cls
    )
    max_diff = max(
        max(
            abs(float(p_v13[i]) - float(s27_preds[str(r["event_id"])]["nba-spread-v13"]))
            for i, r in enumerate(paired)
        ),
        max(
            abs(float(p_res[i]) - float(s27_preds[str(r["event_id"])]["ATS_Res_Ridge"]))
            for i, r in enumerate(paired)
        ),
    )
    if max_diff > 1e-10:
        raise ValueError(f"Artifact parity mismatch vs s27_model_preds.json: max_diff={max_diff:.2e}")

    anch = np.array([float(r["spread_mkt"]["anchor_margin"]) for r in paired], float)
    p_v12 = _norm_cdf_vec((anch - lines) / 13.792)
    v10m = np.array([float(r["v10_avail_m"]) for r in paired], float)
    p_v10 = _norm_cdf_vec((v10m - lines) / 13.542)

    game_records = []
    for i, r in enumerate(paired):
        sm = r["spread_mkt"]
        act_m = float(r["margin"])
        thresh = float(sm["threshold_home_margin"])
        if abs(act_m - thresh) < 1e-9:
            continue
        yh = 1.0 if act_m > thresh else 0.0
        ah, aa = float(sm["ask_home"]), float(sm["ask_away"])
        p_mid = float(sm["mid_home"])
        pv12, pv10, pres, pv13 = float(p_v12[i]), float(p_v10[i]), float(p_res[i]), float(p_v13[i])

        game_records.append(
            {
                "date": r["date"],
                "event_id": r["event_id"],
                "away": r["away_team"],
                "home": r["home_team"],
                "score": f"{r['away_score']}-{r['home_score']}",
                "margin": act_m,
                "line_home": float(sm["line_home"]),
                "winner_ats": "home" if yh > 0.5 else "away",
                "y": yh,
                "ah": ah,
                "aa": aa,
                "pm_mid": p_mid,
                "probs": {
                    "nba-anchor-v12-spread": pv12,
                    "v10_avail": pv10,
                    "ATS_Res_Ridge": pres,
                    "nba-spread-v13": pv13,
                    "pm_mid": p_mid,
                },
                "maj": {
                    "nba-anchor-v12-spread": _pm_trade(pv12, ah, aa, yh, mode="maj", tb_home=pv10),
                    "v10_avail": _pm_trade(pv10, ah, aa, yh, mode="maj"),
                    "ATS_Res_Ridge": _pm_trade(pres, ah, aa, yh, mode="maj"),
                    "nba-spread-v13": _pm_trade(pv13, ah, aa, yh, mode="maj"),
                    "pm_mid": _pm_trade(p_mid, ah, aa, yh, mode="maj"),
                },
                "ev": {
                    "nba-anchor-v12-spread": _pm_trade(pv12, ah, aa, yh, mode="ev"),
                    "v10_avail": _pm_trade(pv10, ah, aa, yh, mode="ev"),
                    "ATS_Res_Ridge": _pm_trade(pres, ah, aa, yh, mode="ev"),
                    "nba-spread-v13": _pm_trade(pv13, ah, aa, yh, mode="ev"),
                    "pm_mid": _pm_trade(p_mid, ah, aa, yh, mode="ev"),
                },
            }
        )

    summary = {}
    for m in ("nba-anchor-v12-spread", "v10_avail", "ATS_Res_Ridge", "nba-spread-v13", "pm_mid"):
        probs = np.clip([g["probs"][m] for g in game_records], 1e-6, 1.0 - 1e-6)
        ys = np.array([g["y"] for g in game_records], float)
        ats = float(np.mean([g["maj"][m]["y_sel"] for g in game_records]))
        brier = float(np.mean((probs - ys) ** 2))
        ll = float(-np.mean(ys * np.log(probs) + (1.0 - ys) * np.log(1.0 - probs)))
        summary[m] = {
            "n": len(game_records),
            "ats": ats,
            "brier": brier,
            "ll": ll,
            "maj_all": _agg_trades([g["maj"][m] for g in game_records]),
            "maj_raw_ge_0": _agg_trades([g["maj"][m] for g in game_records], min_raw=0.0),
            "maj_raw_ge_2": _agg_trades([g["maj"][m] for g in game_records], min_raw=0.02),
            "ev_all": _agg_trades([g["ev"][m] for g in game_records]),
        }
    return game_records, summary


def main() -> None:
    ml_games, ml_sum = _score_ml()
    sp_games, sp_sum = _score_spread()

    lines = [
        "# NBA Moneyline & Spread — Same-Game, Day-by-Day & Game-by-Game Comparison (`2026-10-21 .. 2026-12-12`)",
        "",
        "Percentages and probability cents ONLY. All Polymarket P&L is flat 1U net of `6% * p * (1 - p)` taker fee on identical games.",
        "",
        "## Part 1 — Executive Summary (What Performs Best)",
        "",
        f"### A. Moneyline (Identical `n={len(ml_games)}` S27 Games)",
        "| Model | Role | Winner % (100%) | Brier | LogLoss | MajAll Net / ROI | Best-EV (100%) Net / ROI | EV Net>=0% (`n` / Net) | EV Raw>=5% (`n` / Net) |",
        "|---|---|---:|---:|---:|---|---|---|---|",
    ]
    for m, role in [
        ("v5", "Old champion (`nba-elo-trend-lr-v5`)"),
        ("v11", "Shadow (`nba-elo-logit-v11`)"),
        ("pm_mid", "Market (`pm_mid`)"),
        ("nba-ml-v13", "**New champion (`nba-ml-v13`)**"),
    ]:
        s = ml_sum[m]
        ma, ev, ev0, ev5 = s["maj_all"], s["ev_all"], s["ev_net_ge_0"], s["ev_raw_ge_5"]
        lines.append(
            f"| `{m}` | {role} | {s['wc'] * 100:.2f}% | {s['brier']:.4f} | {s['ll']:.4f} "
            f"| {ma['net']:+.2f}U ({ma['roi'] * 100:+.1f}%) "
            f"| {ev['net']:+.2f}U ({ev['roi'] * 100:+.1f}%) "
            f"| {ev0['n']} / {ev0['net']:+.2f}U ({ev0['roi'] * 100:+.1f}%) "
            f"| {ev5['n']} / {ev5['net']:+.2f}U ({ev5['roi'] * 100:+.1f}%) |"
        )

    lines += [
        "",
        f"### B. Spread (Identical `n={len(sp_games)}` S27 Games)",
        "| Model | Role | ATS % (100%) | Brier | LogLoss | MajAll Net / ROI | Raw>=0% (`n` / Net / ROI) | Best-EV (100%) Net / ROI |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for m, role in [
        ("nba-anchor-v12-spread", "Old / Current (`v12` anchor `lambda=0`)"),
        ("v10_avail", "`nba-player-v10 (avail)`"),
        ("pm_mid", "Market (`pm_mid`)"),
        ("ATS_Res_Ridge", "New candidate (`ATS_Res_Ridge`)"),
        ("nba-spread-v13", "**New ensemble (`nba-spread-v13`)**"),
    ]:
        s = sp_sum[m]
        ma, g0, ev = s["maj_all"], s["maj_raw_ge_0"], s["ev_all"]
        lines.append(
            f"| `{m}` | {role} | {s['ats'] * 100:.2f}% | {s['brier']:.4f} | {s['ll']:.4f} "
            f"| {ma['net']:+.2f}U ({ma['roi'] * 100:+.1f}%) "
            f"| {g0['n']} / {g0['net']:+.2f}U ({g0['roi'] * 100:+.1f}%) "
            f"| {ev['net']:+.2f}U ({ev['roi'] * 100:+.1f}%) |"
        )

    # Day-by-day summary
    ml_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in ml_games:
        ml_by_day[g["date"]].append(g)
    sp_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in sp_games:
        sp_by_day[g["date"]].append(g)
    all_days = sorted(set(ml_by_day) | set(sp_by_day))

    lines += [
        "",
        "## Part 2 — Day-by-Day Same-Game Summary",
        "",
        "| Date | ML `n` | ML `v5` W-L / EV Net | ML `v13` W-L / EV Net | ML Δ EV | SP `n` | SP `v12` W-L / Net | SP `v13` W-L / Net | SP Δ Net |",
        "|---|---:|---|---|---:|---:|---|---|---:|",
    ]
    for d in all_days:
        mg = ml_by_day.get(d, [])
        sg = sp_by_day.get(d, [])
        if mg:
            m5 = _agg_trades([g["maj"]["v5"] for g in mg])
            e5 = _agg_trades([g["ev"]["v5"] for g in mg])
            m13 = _agg_trades([g["maj"]["nba-ml-v13"] for g in mg])
            e13 = _agg_trades([g["ev"]["nba-ml-v13"] for g in mg])
            ml_cols = f"{len(mg)} | {m5['w']}-{m5['l']} / {e5['net']:+.2f}U | {m13['w']}-{m13['l']} / {e13['net']:+.2f}U | {e13['net'] - e5['net']:+.2f}U"
        else:
            ml_cols = "0 | — | — | —"
        if sg:
            s12 = _agg_trades([g["maj"]["nba-anchor-v12-spread"] for g in sg])
            s13 = _agg_trades([g["maj"]["nba-spread-v13"] for g in sg])
            sp_cols = f"{len(sg)} | {s12['w']}-{s12['l']} / {s12['net']:+.2f}U | {s13['w']}-{s13['l']} / {s13['net']:+.2f}U | {s13['net'] - s12['net']:+.2f}U"
        else:
            sp_cols = "0 | — | — | —"
        lines.append(f"| `{d}` | {ml_cols} | {sp_cols} |")

    # Game-by-game Moneyline table
    lines += [
        "",
        f"## Part 3 — Moneyline Game-by-Game (`n={len(ml_games)}`)",
        "",
        "| Date | Matchup | Score | Winner | PM Mid (H) | Ask (A/H) | `v5` Pick (P / EV Net) | `v11` Pick (P / EV Net) | **`nba-ml-v13` Pick (P / EV Net)** |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def _ml_cell(game: dict[str, Any], m: str) -> str:
        t = game["ev"][m]
        side = game["home"].split()[-1] if t["pick_h"] else game["away"].split()[-1]
        mark = "W" if t["y_sel"] > 0.5 else "L"
        maj_lbl = "H" if game["probs"][m] >= 0.5 else "A"
        return f"EV:{side}({t['p_sel'] * 100:.1f}%, {mark}, {t['net_pnl']:+.2f}U) / W:{maj_lbl}"

    for g in ml_games:
        lines.append(
            f"| `{g['date']}` | {g['away']} @ {g['home']} | {g['score']} | {g['winner']} "
            f"| {g['pm_mid'] * 100:.1f}% | {g['aa'] * 100:.0f}¢ / {g['ah'] * 100:.0f}¢ "
            f"| {_ml_cell(g, 'v5')} | {_ml_cell(g, 'v11')} | **{_ml_cell(g, 'nba-ml-v13')}** |"
        )

    # Game-by-game Spread table
    lines += [
        "",
        f"## Part 4 — Spread Game-by-Game (`n={len(sp_games)}`)",
        "",
        "| Date | Matchup | Margin | Line(H) | PM Ask (A/H) | `v12_anchor` Side (P / Net) | `v10_avail` Side (P / Net) | `ATS_Res` Side (P / Net) | **`nba-spread-v13` Side (P / Net)** |",
        "|---|---|---:|---:|---|---|---|---|---|",
    ]

    def _sp_cell(game: dict[str, Any], m: str) -> str:
        t = game["maj"][m]
        side = game["home"].split()[-1] if t["pick_h"] else game["away"].split()[-1]
        mark = "W" if t["y_sel"] > 0.5 else "L"
        return f"{side}({t['p_sel'] * 100:.1f}%, {mark}, {t['net_pnl']:+.2f}U)"

    for g in sp_games:
        lines.append(
            f"| `{g['date']}` | {g['away']} @ {g['home']} | {g['margin']:+.0f} | {g['line_home']:+.1f} "
            f"| {g['aa'] * 100:.0f}¢ / {g['ah'] * 100:.0f}¢ "
            f"| {_sp_cell(g, 'nba-anchor-v12-spread')} | {_sp_cell(g, 'v10_avail')} | {_sp_cell(g, 'ATS_Res_Ridge')} | **{_sp_cell(g, 'nba-spread-v13')}** |"
        )

    text = "\n".join(lines) + "\n"
    assert re.search(r"(?:^|\s)[+-](?:1[0-9]{2}|[2-9][0-9]{2})(?:\s|$)", text) is None
    OUT_MD.write_text(text, encoding="utf-8")

    # Summary JSON + stdout
    day_wins = {
        "ml_ev_days_v13_beats_v5": sum(
            1
            for d in all_days
            if ml_by_day.get(d)
            and _agg_trades([g["ev"]["nba-ml-v13"] for g in ml_by_day[d]])["net"]
            > _agg_trades([g["ev"]["v5"] for g in ml_by_day[d]])["net"]
        ),
        "ml_total_days": sum(1 for d in all_days if ml_by_day.get(d)),
        "sp_maj_days_v13_beats_v12": sum(
            1
            for d in all_days
            if sp_by_day.get(d)
            and _agg_trades([g["maj"]["nba-spread-v13"] for g in sp_by_day[d]])["net"]
            > _agg_trades([g["maj"]["nba-anchor-v12-spread"] for g in sp_by_day[d]])["net"]
        ),
        "sp_total_days": sum(1 for d in all_days if sp_by_day.get(d)),
    }
    payload = {"ml_summary": ml_sum, "spread_summary": sp_sum, "day_wins": day_wins}
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines) and {OUT_JSON}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
